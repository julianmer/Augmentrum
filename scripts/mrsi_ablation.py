####################################################################################################
#                                          mrsi_ablation.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-11-19                                                                              #
#                                                                                                  #
# Purpose: The augmentation ablation on in-vivo MRSI: does Augmentrum help the single-voxel        #
#          study's self-supervised quantification network on the voxels of the CHBH 2-D            #
#          semi-LASER scans (Zenodo 7701228, 8 subjects x 3 runs)? Trains on the voxels of 1-6     #
#          subjects without augmentation, with the single-voxel study's modules, with spatial      #
#          transforms of the grid and with both, and scores it on simulated spectra with known     #
#          concentrations and on the held-out subjects' repeatability over the three runs, beside  #
#          FSL-MRS.                                                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import svs_ablation as svs
import svs_figures as svf


#**************#
#   settings   #
#**************#
DATA_DIR = 'data/chbh_2d_slaser_mrsi/bids/chbh_2d_slaser_mrsi_bids'
BASIS_DIR = 'data/basis_sets/sLASER_TE40_3T_MM'
FSL_DIR = 'results/chbh/fslmrs'
OUT = 'results/chbh/ablation'
TESTSET_DIR = 'results/chbh/testset'
TESTSET = f'{TESTSET_DIR}/test_n1000_s0.npz'

BW, POINTS = 2000.0, 1024
IGNORED = ('Glc',)                          # as in the FSL-MRS fits
PPM_NOISE = -2.0                            # below it: a signal-free region for the noise SD
SNR_MIN = 10.0                              # a voxel's NAA peak over the noise SD, to be used
FSL_CRLB_MAX = 20.0                         # percent, total creatine: the report's voxels

SUBJECTS = tuple(f'sub-{i:02d}' for i in range(1, 9))
RUNS = (1, 2, 3)
FOLDS = {k: SUBJECTS[2 * k:2 * k + 2] for k in range(4)}    # fold k holds out 2k+1, 2k+2
N_SUBJECTS = (1, 2, 4, 6)

MM = ('MM09', 'MM12', 'MM14', 'MM17', 'MM21')
TCR = ('Cr', 'PCr')
RATIOS = {'tNAA': ('NAA', 'NAAG'), 'tCho': ('PCh', 'GPC'), 'Glx': ('Glu', 'Gln'), 'mI': ('Ins',),
          'GSH': ('GSH',)}

TRAIN = dict(svs.TRAIN, batch=4, max_steps=100_000, eval_every=5000)    # batch: scans per step

#: the grid's transforms, each with probability 1/2 per scan, sizes as in the reconstruction study
#: (a translation_frac of 0.05 shifts by up to 2.5 % of the field of view, 0.4 voxels); read by
#: sinc interpolation, which keeps the noise
SPATIAL = {'spatial_augmentations': dict(dim=3, prob=0.5, interpolation='sinc',
                                         translation_frac=0.05, max_z_angle_deg=15.0,
                                         max_random_angle_deg=0.0, zoom_min=0.9, zoom_max=1.1,
                                         shear_max=0.05, allow_rot90=False)}
# name -> (spatial transforms, spectral modules)
CONDITIONS = {'none': (False, False), 'spectral': (False, True), 'spatial': (True, False),
              'both': (True, True)}


#: the recipe's modules that size what they add against the spectrum's maximum, which in these
#: scans is the residual water, WATER_REF times the metabolites' maximum (median of the test set's
#: rows): their sizes are divided by it, the noise's SNR multiplied
WATER_REF = 4.3
AGAINST_MAXIMUM = ('artificial_peaks', 'baseline', 'macromolecules', 'spurious_echoes')
#: where the voxels spread further than the recipe's range: +- half their p5-p95 spread (the rows)
RANGES = {'frequency_shift': {'shift_hz': [-5.0, 5.0]},
          'phase_shift': {'zero_order_deg': [-86.0, 86.0]}}


def spectral_modules():
    """
    The modules of the single-voxel grid's best condition (all-full), without its samplers, their
    sizes set for these scans ("WATER_REF", "RANGES").
    """
    best = next(s for s in svs.grid_specs() if s['name'] == 'all-full')
    modules = []
    for entry in best['modules']:
        (name, kwargs), = entry.items()
        if name in AGAINST_MAXIMUM:
            (name, kwargs), = svs.weaker(entry, 1 / WATER_REF).items()
        elif name == 'noise':
            kwargs = dict(kwargs, snr=[snr * WATER_REF for snr in kwargs['snr']])
        modules.append({name: dict(kwargs, **RANGES.get(name, {}))})
    return svs._ranges(modules)


def pipeline_spec(condition):
    """A condition's pipeline: the grid's transforms, the 'grid' tap (the voxels' SNR), modules."""
    spatial, spectral = CONDITIONS[condition]
    return (([dict(SPATIAL)] if spatial else []) + ['tap:grid']
            + (spectral_modules() if spectral else []))


#**************#
#   the data   #
#**************#
def fold_subjects(fold):
    """(the fold's 6 training subjects in their fixed order of addition, its 2 held-out ones)."""
    held_out = FOLDS[fold]
    rest = [s for s in SUBJECTS if s not in held_out]
    order = np.random.default_rng([svs.SUBSET_SEED, fold]).permutation(len(rest))
    return [rest[i] for i in order], list(held_out)


def load_scans(subjects, data_dir=DATA_DIR):
    """The subjects' scans as NIfTI-MRS (16, 16, 1, T), every run, with their names."""
    from fsl_mrs.utils import mrs_io

    names = [f'{s}_run-{r}' for s in subjects for r in RUNS]
    return [mrs_io.read_FID(f'{data_dir}/{n[:6]}/mrs/{n}_mrsi.nii.gz') for n in names], names


def load_basis(basis_dir=BASIS_DIR):
    """The semi-LASER basis on the scans' grid (2000 Hz, 1024 points), without "IGNORED"."""
    basis = svs.load_basis(basis_dir, BW, POINTS)
    keep = [i for i, n in enumerate(basis.names) if n not in IGNORED]
    basis.fids, basis.names = basis.fids[:, keep], [basis.names[i] for i in keep]
    return basis


def to_grid(fid):
    """Scans (..., X, Y, 1, T) as Augmentrum gives them -> (..., X, Y, T) in single precision."""
    return fid[..., 0, :].to(torch.complex64)


#**************************************************************************************************#
#                                         Class MRSIStream                                         #
#**************************************************************************************************#
#                                                                                                  #
# One run's data: an infinite training stream of voxel spectra and the held-out subjects' voxels.  #
#                                                                                                  #
#**************************************************************************************************#
class MRSIStream:
    """
    One run's data: an infinite training stream of voxel spectra and the held-out subjects' voxels.

    A step draws *batch_size* of the training subjects' scans through the condition's pipeline
    and keeps every voxel whose NAA peak stands "SNR_MIN" above the noise, judged on the grid
    as transformed and before the modules.
    """

    def __init__(self, condition, fold, n_subjects, basis, seed=0, batch_size=4, device='cuda',
                 data_dir=DATA_DIR):
        from augmentrum import Augmentrum

        train, self.val_subjects = fold_subjects(fold)
        self.train_subjects = train[:n_subjects]
        self.device, self.data_dir = torch.device(device), data_dir
        self.spec = pipeline_spec(condition)
        ppm = torch.as_tensor(basis.ppm)
        self.naa = ((ppm > svs.PPM_NAA[0]) & (ppm < svs.PPM_NAA[1])).to(self.device)
        self.noise = (ppm < PPM_NOISE).to(self.device)

        data, self.train_scans = load_scans(self.train_subjects, data_dir)
        self.aug = Augmentrum(
            data=data, split_indices={'train': list(range(len(data)))},
            pipelines={'train': self.spec}, modes={'train': 'on-the-fly'},
            outputs={'train': ('data', 'grid')}, batch_size=batch_size, device=str(self.device),
            seed=seed, volatile=True)
        self._train = None

    def usable(self, fid):
        """Voxels (..., X, Y) of scans (..., X, Y, T) with an NAA peak above the noise."""
        spec = torch.fft.fft(fid, dim=-1).abs()
        return spec[..., self.naa].amax(-1) > SNR_MIN * spec[..., self.noise].std(-1)

    def next_batch(self):
        """The usable voxels of the step's scans, (V, 2, T): the network's input and loss target."""
        if self._train is None:
            self._train = iter(self.aug.dataloader(split='train'))
        data, grid = (to_grid(a) for a in next(self._train))
        return svs.to_network(data[self.usable(grid)])

    def validation(self):
        """
        The held-out subjects' voxels that are usable in every run: (x (V, runs, 2, T), voxels
        (V, 3): the subject's number and the grid position).
        """
        xs, voxels = [], []
        for subject in self.val_subjects:
            scans, _ = load_scans([subject], self.data_dir)
            fid = to_grid(torch.as_tensor(np.stack([np.asarray(s[:]) for s in scans]),
                                          device=self.device))
            ok = self.usable(fid).all(0)
            xs.append(torch.stack([svs.to_network(run[ok]) for run in fid], dim=1))
            voxels += [(int(subject[-2:]), int(i), int(j)) for i, j in ok.nonzero()]
        return torch.cat(xs), np.array(voxels)

    def describe(self):
        return dict(train_subjects=self.train_subjects, val_subjects=self.val_subjects,
                    train_scans=self.train_scans, pipeline=repr(self.spec))


#*************#
#   scoring   #
#*************#
def ratios(theta, names, which=RATIOS):
    """Concentrations (..., n) -> the ratios *which* to total creatine (..., len(which))."""
    total = lambda parts: sum(theta[..., names.index(p)] for p in parts)
    return np.stack([total(parts) / total(TCR) for parts in which.values()], axis=-1)


def repeatability(v):
    """
    A ratio over voxels and runs (V, runs): the median within-voxel coefficient of variation in
    percent, and the one-way intraclass correlation ICC(1, 1), the share of the variance that is
    between voxels (a constant output has a perfect CV and no ICC).
    """
    runs = v.shape[1]
    with np.errstate(invalid='ignore', divide='ignore'):
        cv = 100 * np.nanmedian(v.std(1, ddof=1) / v.mean(1))
    between, within = runs * v.mean(1).var(ddof=1), v.var(1, ddof=1).mean()
    return cv, (between - within) / (between + (runs - 1) * within)


def scores(r, which=RATIOS):
    """Ratios (V, runs, len(which)) -> {cv_<ratio>, icc_<ratio>, icc_mean}."""
    out = {}
    for i, key in enumerate(which):
        out[f'cv_{key}'], out[f'icc_{key}'] = repeatability(r[..., i])
    out['icc_mean'] = float(np.mean([out[f'icc_{key}'] for key in which]))
    return out


@torch.no_grad()
def predict(net, model, x, which=RATIOS):
    """Held-out voxels (V, runs, 2, T) -> their ratios (V, runs, len(which)), eval mode."""
    net.eval()
    theta = net.predict(x.flatten(0, 1))[:, model.layout['con']]
    net.train()
    return ratios(theta.reshape(*x.shape[:2], -1).double().cpu().numpy(), model.names, which)


def fsl_ratios(voxels, fsl_dir=FSL_DIR, which=RATIOS):
    """
    FSL-MRS' ratios at *voxels* (V, 3) in every run, (V, runs, len(which)); nan where its total
    creatine is not fitted to "FSL_CRLB_MAX" percent.
    """
    import nibabel as nib

    def read(subject, run, name):
        path = f'{fsl_dir}/sub-{subject:02d}_run-{run}/{name}.nii.gz'
        return np.asarray(nib.load(path).dataobj)[:, :, 0]

    total = lambda subject, run, parts: read(subject, run, 'concs/raw/' + '+'.join(parts))

    out = np.full((len(voxels), len(RUNS), len(which)), np.nan)
    for subject in np.unique(voxels[:, 0]):
        here = voxels[:, 0] == subject
        i, j = voxels[here, 1], voxels[here, 2]
        for r, run in enumerate(RUNS):
            tcr = total(subject, run, TCR)[i, j]
            crlb = read(subject, run, 'uncertainties/' + '+'.join(TCR) + '_sd')[i, j]
            fitted = (tcr > 0) & (crlb > 0) & (crlb < FSL_CRLB_MAX)
            for k, parts in enumerate(which.values()):
                with np.errstate(invalid='ignore', divide='ignore'):
                    out[here, r, k] = np.where(fitted, total(subject, run, parts)[i, j] / tcr,
                                               np.nan)
    return out


#**************#
#   test set   #
#**************#
# A test-set row copies one voxel as FSL-MRS quantified it, the single-voxel study's way (its
# "fitted_row"): FSL-MRS' concentrations are the truth, and the lineshape, shift, phases and a
# smooth baseline are fitted to the voxel itself with those concentrations held up to one factor.
ROW_BASELINE_POINTS = 40                    # a causal FID of 20 ms, as the single-voxel study's
ROW_STARTS = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)     # zero-order phases the fit starts from
ROWS_PER_SCAN = 30
ROW_RESID_MAX = 2.5                         # a row's residual / noise, to enter the test set


def fit_rows(fids, con, basis, steps=3000, lr=0.02):
    """
    Rows ("svs.simulate_rows") of voxels: *con* (V, n) held up to a factor per voxel, model PB (a
    shared Voigt plus a Lorentzian per basis spectrum within Osprey's bounds, one shift, zero- and
    first-order phase) and the baseline FID fitted to *fids* (V, T) on the window, all voxels at
    once by Adam from every phase of "ROW_STARTS", the best start kept per voxel.

    Returns:
        (rows in the data's units, each row's residual / noise over the window).
    """
    n, T, M = len(basis.names), len(basis.t), ROW_BASELINE_POINTS
    w = slice(*basis.window())
    t = torch.as_tensor(basis.t)
    f = torch.as_tensor(np.fft.fftfreq(T, d=1.0 / basis.bw))[w]
    B = torch.as_tensor(basis.fids)
    dmax = torch.as_tensor([svs.PB_DELTA_MAX_MM if nm in MM else svs.PB_DELTA_MAX
                            for nm in basis.names])
    spec = np.fft.fft(fids, axis=-1)
    scale = np.abs(spec[:, w]).max(1)
    y = torch.as_tensor(spec[:, w] / scale[:, None])
    c = torch.as_tensor(con / con.max(1, keepdims=True))

    def parts(z):
        gamma = F.softplus(z['gamma'])[:, None] + dmax * torch.sigmoid(z['delta'])
        sigma, phi1 = F.softplus(z['sigma']), 3e-3 * torch.tanh(z['phi1'])
        return torch.exp(z['factor'])[:, None] * c, gamma, sigma, z['eps'], z['phi0'], phi1

    def spectrum(z):
        a, gamma, sigma, eps, phi0, phi1 = parts(z)
        decay = torch.exp(-(gamma[:, None, :] + (sigma ** 2)[:, None, None] * t[:, None])
                          * t[:, None])
        fid = torch.exp(-1j * eps[:, None] * t) * torch.einsum('vtn,tn,vn->vt', decay + 0j, B,
                                                               a + 0j)
        base = torch.fft.fft(F.pad(0.02 * torch.view_as_complex(z['baseline']), (0, T - M)))
        return (torch.exp(-1j * (phi0[:, None] + phi1[:, None] * f)) * torch.fft.fft(fid)[:, w]
                + base[:, w]), base

    best = None
    for start in ROW_STARTS:
        V = len(fids)
        z = {k: torch.full((V,), v, dtype=torch.float64, requires_grad=True)
             for k, v in dict(factor=-7.0, gamma=3.0, sigma=8.0, eps=0.0, phi0=start,
                              phi1=0.0).items()}
        z['delta'] = torch.full((V, n), -3.0, dtype=torch.float64, requires_grad=True)
        z['baseline'] = torch.zeros(V, M, 2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam(z.values(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            cost = (spectrum(z)[0] - y).abs().pow(2).mean(1)
            opt.zero_grad()
            cost.sum().backward()
            opt.step()
            schedule.step()
        with torch.no_grad():
            model, base = spectrum(z)
            cost = (model - y).abs().pow(2).mean(1)
            a, gamma, sigma, eps, phi0, phi1 = parts(z)
            curve = torch.zeros(V, T, dtype=base.dtype)
            curve[:, w] = base[:, w]
            found = dict(cost=cost, con=a, gamma=gamma, sigma=sigma, phi0=phi0.detach(),
                         eps=eps.detach()[:, None].expand(V, n), phi1=phi1, baseline=curve)
        if best is None:
            best = found
        else:
            better = found['cost'] < best['cost']
            best = {k: torch.where(better.reshape(-1, *[1] * (v.dim() - 1)), found[k], v)
                    for k, v in best.items()}
    rows = {k: best[k].numpy() for k in svs.ROW_KEYS}
    rows['con'], rows['baseline'] = rows['con'] * scale[:, None], rows['baseline'] * scale[:, None]
    noise = np.array([svs.spec_noise_sd(s, basis.ppm) for s in spec])
    return rows, np.sqrt(best['cost'].numpy() / 2) * scale / noise


def rows(args):
    """
    The row pool: "ROWS_PER_SCAN" voxels of every scan, drawn among those whose total creatine
    FSL-MRS fitted to "FSL_CRLB_MAX" percent, as "fit_rows" fits them. Saves <out>/rows.npz with
    each row's scan, voxel, NAA SNR and residual / noise.
    """
    import nibabel as nib

    basis = load_basis(args.basis_dir)
    rng = np.random.default_rng(0)
    fids, con, stems, voxels = [], [], [], []
    for scan, name in zip(*load_scans(SUBJECTS, args.data_dir)):
        read = lambda k: np.asarray(nib.load(f'{args.fsl_dir}/{name}/{k}.nii.gz').dataobj)[:, :, 0]
        crlb = read('uncertainties/' + '+'.join(TCR) + '_sd')
        fitted = np.argwhere((crlb > 0) & (crlb < FSL_CRLB_MAX))
        i, j = fitted[rng.choice(len(fitted), min(ROWS_PER_SCAN, len(fitted)), replace=False)].T
        fids.append(np.asarray(scan[:])[i, j, 0])
        con.append(np.clip(np.stack([read(f'concs/raw/{n}') for n in basis.names], -1)[i, j],
                           0, None))
        stems += [name] * len(i)
        voxels += list(zip(i, j))
    fids = np.concatenate(fids)
    fitted_rows, resid = fit_rows(fids, np.concatenate(con), basis, steps=args.steps)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'rows.npz')
    np.savez(path, **fitted_rows, stem=np.array(stems), voxel=np.array(voxels),
             snr=svs.scan_snr(fids, basis.ppm), resid=resid, names=np.array(basis.names))
    print(f'{path}: {len(resid)} rows, residual / noise median {np.median(resid):.2f}, '
          f'{int((resid < ROW_RESID_MAX).sum())} below {ROW_RESID_MAX}')


def testset(args):
    """
    The test set: *n* rows drawn with replacement from the pool's rows that copy their voxel to
    "ROW_RESID_MAX" times its noise, jittered, scaled and noised as the single-voxel study's
    ("svs.generate_testset": log-normal jitter on concentrations, widths and the baseline, normal
    jitter on shift and phases, the median total creatine at *tcr_ref*, white noise to the SNR of
    a random row's voxel), saved as a "svs.TestSet".
    """
    basis = load_basis(args.basis_dir)
    z = np.load(os.path.join(args.out, 'rows.npz'))
    good = z['resid'] < ROW_RESID_MAX
    pool = {k: z[k][good] for k in svs.ROW_KEYS}
    rng = np.random.default_rng([args.seed, 1729])
    n, jitter = args.n, args.jitter
    idx = rng.integers(0, int(good.sum()), n)
    p = {k: np.array(v[idx]) for k, v in pool.items()}
    spread = dict(eps=float(svs._spread(pool['eps'].mean(1))),
                  phi0=float(svs._spread(np.angle(np.exp(1j * pool['phi0'])))),
                  phi1=float(svs._spread(pool['phi1'])))
    for k in ('con', 'gamma', 'sigma'):
        p[k] = p[k] * np.exp(jitter * rng.standard_normal(p[k].shape))
    p['baseline'] = p['baseline'] * np.exp(jitter * rng.standard_normal(n))[:, None]
    p['eps'] = p['eps'] + jitter * spread['eps'] * rng.standard_normal(n)[:, None]
    p['phi0'] = np.angle(np.exp(1j * p['phi0']))
    for k in ('phi0', 'phi1'):
        p[k] = p[k] + jitter * spread[k] * rng.standard_normal(n)
    tcr = [basis.names.index(m) for m in TCR]
    scale = args.tcr_ref / float(np.median(pool['con'][:, tcr].sum(1)))
    p['con'], p['baseline'] = p['con'] * scale, p['baseline'] * scale

    snr = rng.choice(z['snr'][good], n) * np.exp(args.snr_jitter * rng.standard_normal(n))
    clean = svs.simulate_rows(p, basis)
    naa = (basis.ppm >= svs.PPM_NAA[0]) & (basis.ppm <= svs.PPM_NAA[1])
    sd = np.abs(clean[:, naa]).max(axis=1) / snr
    noisy = clean + sd[:, None] * (rng.standard_normal(clean.shape)
                                   + 1j * rng.standard_normal(clean.shape))
    spectra = np.stack((noisy.real, noisy.imag), axis=1).astype(np.float32)
    config = json.dumps(dict(seed=args.seed, n=n, jitter=jitter, snr_jitter=args.snr_jitter,
                             tcr_ref=args.tcr_ref, rows=int(good.sum()), names=basis.names),
                        sort_keys=True)
    path = os.path.join(args.out, f'test_n{n}_s{args.seed}.npz')
    np.savez(path, spectra=spectra, **p, snr=snr, noise_sd=sd, names=np.array(basis.names),
             config=config, hash=hashlib.sha256(spectra.tobytes()).hexdigest()[:16],
             stem=z['stem'][good][idx])
    print(f'{path}: {n} spectra from {int(good.sum())} rows, SNR median {np.median(snr):.0f}')


@torch.no_grad()
def test_scores(net, test, names, device):
    """The network's concentration scores on the test set ("svs.concentration_metrics")."""
    pred = test.predict(net, device)[:, :len(names)]
    return svs.concentration_metrics(pred, test.concentrations, names, mm_names=MM)


#**************#
#   training   #
#**************#
def run_id(cfg):
    return f"{cfg['condition']}__n{cfg['n_subjects']}__f{cfg['fold']}__s{cfg['seed']}"


def train(cfg):
    """
    One run (condition, n_subjects, fold, seed): trains on the fly for max_steps, scores the test
    set and the held-out voxels every eval_every steps and saves the last weights, their test
    scores and the held-out voxels' ratios. A finished run is skipped.
    """
    rid = run_id(cfg)
    run_dir = os.path.join(cfg['out'], 'runs', rid)
    result_path = os.path.join(run_dir, 'result.json')
    if os.path.isfile(result_path):
        print(f'[skip] {rid} is finished', flush=True)
        return
    os.makedirs(run_dir, exist_ok=True)
    t_start = time.time()
    device = torch.device(cfg['device'])
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    basis = load_basis(cfg['basis_dir'])
    model = svs.SignalModel(basis, 'A').to(device)
    net = svs.QuantNet(model, width=cfg['width'], depth=cfg['depth'],
                       activation=cfg['activation'], dropout=cfg['dropout']).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
    stream = MRSIStream(cfg['condition'], cfg['fold'], cfg['n_subjects'], basis, seed=cfg['seed'],
                        batch_size=cfg['batch'], device=device, data_dir=cfg['data_dir'])
    x_val, voxels = stream.validation()
    test = svs.TestSet(cfg['testset'])
    if test.names != model.names:
        raise ValueError('the test set and the basis name their spectra differently')

    history, running = [], []
    net.train()
    for step in range(1, cfg['max_steps'] + 1):
        x = stream.next_batch()
        theta_n, norm = net(x)
        loss = svs.spectral_loss(model, theta_n, x, norm).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.detach())
        if step % cfg['eval_every'] and step != cfg['max_steps']:
            continue
        tested = test_scores(net, test, model.names, device)
        row = dict(step=step, train_loss=float(torch.stack(running).mean()),
                   val_loss=svs.validate(net, model, x_val.flatten(0, 1)),
                   test_mosae=tested['mosae'], test_ccc_mean=tested['ccc_mean'],
                   **scores(predict(net, model, x_val)))
        if not np.isfinite(row['train_loss']):
            raise FloatingPointError(f'non-finite training loss at step {step}')
        history.append(row)
        running = []
        svs.write_curve(history, os.path.join(run_dir, 'curve.csv'))
        print(f"{rid} step {step:7d}  train {row['train_loss']:.3e}  val {row['val_loss']:.3e}  "
              f"test MOSAE {row['test_mosae']:.3f}  "
              + '  '.join(f"{k} {row[f'cv_{k}']:.1f} % {row[f'icc_{k}']:.2f}" for k in RATIOS)
              + f"  ({(time.time() - t_start) / step * 1e3:.0f} ms/step)", flush=True)

    svs.atomic_save(net.state_dict(), os.path.join(run_dir, 'final.pt'))
    np.savez(os.path.join(run_dir, 'predictions.npz'), ratios=predict(net, model, x_val),
             voxels=voxels, names=np.array(list(RATIOS)))
    svs.write_json(dict(run_id=rid, config=cfg, data=stream.describe(), names=model.names,
                        n_voxels=len(voxels), history=history, test=tested,
                        testset=dict(path=test.path, hash=test.hash),
                        total_s=time.time() - t_start,
                        finished=time.strftime('%Y-%m-%d %H:%M:%S')), result_path)


def grid(args):
    """Every condition at every training-set size in every fold, one run after another."""
    for fold in FOLDS:
        for n in N_SUBJECTS:
            for condition in CONDITIONS:
                train(dict(vars(args), condition=condition, n_subjects=n, fold=fold))


#************#
#   report   #
#************#
def report(args):
    """
    Every finished run's test scores, and its repeatability beside FSL-MRS' on the same voxels
    (those whose total creatine it fitted in every run) with the two methods' rank correlation
    over voxels; the table per fold as CSV and the folds' means printed.
    """
    from scipy.stats import spearmanr

    rows = []
    for path in sorted(glob.glob(os.path.join(args.out, 'runs', '*', 'result.json'))):
        with open(path) as f:
            result = json.load(f)
        cfg = result['config']
        pred = np.load(os.path.join(os.path.dirname(path), 'predictions.npz'))
        fsl = fsl_ratios(pred['voxels'], args.fsl_dir)
        ok = np.isfinite(fsl).all((1, 2))
        net, fsl = pred['ratios'][ok], fsl[ok]
        for i, key in enumerate(RATIOS):
            (cv, icc), (fsl_cv, fsl_icc) = repeatability(net[..., i]), repeatability(fsl[..., i])
            rows.append(dict(condition=cfg['condition'], n_subjects=cfg['n_subjects'],
                             fold=cfg['fold'], seed=cfg['seed'], mosae=result['test']['mosae'],
                             ccc_mean=result['test']['ccc_mean'], ratio=key,
                             voxels=int(ok.sum()),
                             cv=cv, icc=icc, fsl_cv=fsl_cv, fsl_icc=fsl_icc,
                             agreement=spearmanr(net[..., i].mean(1), fsl[..., i].mean(1))[0]))
    if not rows:
        print(f'no finished runs in {args.out}')
        return
    table = os.path.join(args.out, 'repeatability.csv')
    with open(table, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    mean = lambda sel, col: np.mean([r[col] for r in sel])
    sizes = sorted({r['n_subjects'] for r in rows})
    print('test set, MOSAE | mean CCC, means over the folds\n' + f'{"subjects":10s}'
          + ''.join(f'{n:>16d}' for n in sizes))
    for condition in CONDITIONS:
        line = ''
        for n in sizes:
            sel = [r for r in rows if r['n_subjects'] == n and r['condition'] == condition]
            line += (f'{mean(sel, "mosae"):9.3f} | {mean(sel, "ccc_mean"):.2f}' if sel
                     else f'{"":16s}')
        print(f'{condition:10s}{line}')
    print()
    print('CV in percent | ICC | rank correlation with FSL-MRS, means over the folds')
    for n in sizes:
        at_n = [r for r in rows if r['n_subjects'] == n]
        folds = len({r['fold'] for r in at_n})
        print(f'\n{n} training subjects ({folds} folds)\n{"":10s}'
              + ''.join(f'{key:>22s}' for key in RATIOS))
        print(f'{"FSL-MRS":10s}' + ''.join(
            f'{mean(sel, "fsl_cv"):9.1f} | {mean(sel, "fsl_icc"):.2f}       '
            for sel in ([r for r in at_n if r['ratio'] == key] for key in RATIOS)))
        for condition in CONDITIONS:
            line = ''
            for key in RATIOS:
                sel = [r for r in at_n if r['ratio'] == key and r['condition'] == condition]
                line += (f'{mean(sel, "cv"):9.1f} | {mean(sel, "icc"):.2f} | '
                         f'{mean(sel, "agreement"):.2f}' if sel else f'{"":22s}')
            print(f'{condition:10s}{line}')
    print(f'\n{table}')


#*************#
#   figures   #
#*************#
GRID_DIR = 'results/chbh/spatial_grid'
LOSO_DIR = 'results/chbh/spatial_grid_n7'       # grid.py --loso: 7 subjects, one held out per fold
SIZES = N_SUBJECTS + (7,)
FIGURES = 'results/chbh/figures/spatial_grid'
#: the spatial grid's networks (its grid.py variants): (variant, label, colour, marker)
GRID_NETS = (('none', 'No augmentation', svf.NONE_COLOR, 'o'),
             ('shift', 'Sub-voxel shift', svf.BEST_SINGLE_COLOR, 's'),
             ('spatial', 'Spatial transforms', svf.AUGMENTRUM, '^'))
EARLY = ('Stopped early', '#999999', 'v')
FSL = ('FSL-MRS', '#EE7733')


def grid_runs(grid_dir, fsl_dir):
    """
    The spatial grid's runs {(variant, n, fold): history, the held-out ratios at every evaluation
    on the voxels FSL-MRS fitted in every run, the evaluation of lowest held-out loss}, and
    FSL-MRS' ratios on those voxels per fold.
    """
    runs, fsl = {}, {}
    for variant, *_ in GRID_NETS:
        for path in glob.glob(os.path.join(grid_dir, variant, 'runs', '*', 'result.json')):
            with open(path) as f:
                result = json.load(f)
            fold, run_dir = result['config']['fold'], os.path.dirname(path)
            if fold not in fsl:
                fsl[fold] = fsl_ratios(np.load(os.path.join(run_dir, 'predictions.npz'))['voxels'],
                                       fsl_dir)
            ok = np.isfinite(fsl[fold]).all((1, 2))
            kept = np.load(os.path.join(run_dir, 'predictions_history.npz'))
            runs[variant, result['config']['n_subjects'], fold] = dict(
                history=result['history'], ratios=kept['ratios'][:, ok], best=int(kept['best']))
    return runs, {fold: r[np.isfinite(r).all((1, 2))] for fold, r in fsl.items()}


def at(run, k, metric):
    """A run's *metric* ('mosae', 'icc_mean' or 'icc_<ratio>') at its evaluation *k*."""
    return run['history'][k]['test_mosae'] if metric == 'mosae' else scores(run['ratios'][k])[metric]


def folds(runs, variant, n):
    return [runs[key] for key in sorted(runs) if key[:2] == (variant, n)]


def entries(plt, nets=GRID_NETS, markers=True, early=False, fsl=False):
    """The legend's entries: the networks, no augmentation stopped at its lowest held-out loss
    and FSL-MRS."""
    rows = [plt.Line2D([], [], color=color, marker=marker if markers else None, ms=3.4, lw=1.2,
                       mec='white', mew=0.4, label=text) for _, text, color, marker in nets]
    if early:
        rows.append(plt.Line2D([], [], color=EARLY[1], marker=EARLY[2], ms=3.4, lw=1.0,
                               mec='white', mew=0.4, label=EARLY[0]))
    if fsl:
        rows.append(plt.Line2D([], [], color=FSL[1], lw=1.2, ls=svf.DASH, label=FSL[0]))
    return rows


def legend_above(fig, rows, pad=0.02):
    """One legend for every panel: a centred row above them."""
    boxes = [ax.get_position() for ax in fig.axes]
    fig.legend(handles=rows, loc='lower center', ncol=len(rows),
               bbox_to_anchor=((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2,
                               max(b.y1 for b in boxes) + pad))


def against_subjects(ax, runs, fsl, metric):
    """The networks at their last step and no augmentation stopped early against the training
    subjects (mean over the folds, band: +- SE), FSL-MRS dashed where *metric* is a
    repeatability."""
    for variant, text, color, marker in GRID_NETS + (('none', *EARLY),):
        early = text == EARLY[0]
        values = [[at(r, r['best'] if early else -1, metric) for r in folds(runs, variant, n)]
                  for n in SIZES]
        svf.fold_band(ax, SIZES, values, color, marker, lw=1.0 if early else 1.2)
    if metric != 'mosae':
        ax.axhline(np.mean([scores(r)[metric] for r in fsl.values()]), color=FSL[1], lw=1.2,
                   ls=svf.DASH, zorder=1)
    ax.set_xlim(0.7, 7.3)
    ax.set_xticks(SIZES)
    ax.set_xlabel('In-vivo training subjects')
    svf.grid(ax, 'y')


def fig_subjects(runs, fsl, out):
    """Test MOSAE and the held-out repeatability against the training subjects."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 2.6), gridspec_kw=dict(wspace=0.3))
    for ax, metric, ylabel in ((axes[0], 'mosae', 'Test MOSAE'),
                               (axes[1], 'icc_mean', 'Repeatability, mean ICC')):
        against_subjects(ax, runs, fsl, metric)
        ax.set_ylabel(ylabel)
    legend_above(fig, entries(plt, early=True, fsl=True))
    svf.save(fig, out, 'chbh_subjects')
    plt.close(fig)


def fig_ratios(runs, fsl, out):
    """The held-out repeatability of every ratio against the training subjects."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, len(RATIOS), figsize=(svf.COL2, 2.0), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    for ax, key in zip(axes, RATIOS):
        against_subjects(ax, runs, fsl, f'icc_{key}')
        ax.set_title(f'{svf.label(key)} / tCr')
        ax.set_xlabel('')
    fig.supxlabel('In-vivo training subjects', y=-0.06, fontsize=7.5)
    axes[0].set_ylabel('Repeatability, ICC')
    legend_above(fig, entries(plt, early=True, fsl=True), pad=0.1)
    svf.save(fig, out, 'chbh_ratios')
    plt.close(fig)


def fig_gain(runs, out):
    """What each augmentation changes against no augmentation, fold by fold (the same held-out
    subjects), both at the last step: the folds open, their mean +- SE filled."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 2.6), gridspec_kw=dict(wspace=0.35))
    for ax, metric, ylabel, change in (
            (axes[0], 'mosae', 'Test MOSAE against\nno augmentation [%] (↓ better)',
             lambda v, b: 100 * (v - b) / b),
            (axes[1], 'icc_mean', 'Mean ICC against\nno augmentation (↑ better)',
             lambda v, b: v - b)):
        for (variant, text, color, marker), dx in zip(GRID_NETS[1:], (-0.12, 0.12)):
            for n in SIZES:
                d = np.array([change(at(runs[variant, n, fold], -1, metric),
                                     at(runs['none', n, fold], -1, metric))
                              for v, m, fold in sorted(runs)
                              if (v, m) == (variant, n) and ('none', n, fold) in runs])
                m, se = svf.mean_se(d)
                ax.plot(np.full(len(d), n + dx), d, ls='none', marker=marker, ms=2.4,
                        mfc='white', mec=color, mew=0.6, alpha=0.8, zorder=2)
                ax.errorbar(n + dx, m, yerr=se, fmt=marker, color=color, ms=4, mec='white',
                            mew=0.4, elinewidth=1.0, capsize=0, zorder=3)
        ax.axhline(0, color=svf.NONE_COLOR, lw=0.9, zorder=1)
        ax.set_xlim(0.5, 7.5)
        ax.set_xticks(SIZES)
        ax.set_xlabel('In-vivo training subjects')
        ax.set_ylabel(ylabel)
        svf.grid(ax, 'y')
    legend_above(fig, entries(plt, GRID_NETS[1:])
                 + [plt.Line2D([], [], ls='none', marker='o', ms=2.6, mfc='white',
                               mec=svf.NONE_COLOR, mew=0.6, label='One fold')])
    svf.save(fig, out, 'chbh_gain')
    plt.close(fig)


def fig_training(runs, out):
    """Test MOSAE and the held-out repeatability over training (mean over the folds, band: +-
    SE), one column per training-set size; no augmentation's evaluation of lowest held-out loss
    marked in every fold."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(2, len(SIZES), figsize=(svf.COL2, 3.8), sharex=True,
                             sharey='row', gridspec_kw=dict(wspace=0.12, hspace=0.12))
    for row, (metric, ylabel) in enumerate((('mosae', 'Test MOSAE'),
                                            ('icc_mean', 'Repeatability, mean ICC'))):
        for col, n in enumerate(SIZES):
            ax = axes[row, col]
            for variant, text, color, _ in GRID_NETS:
                rs = folds(runs, variant, n)
                if not rs:
                    continue
                steps = np.array([h['step'] for h in rs[0]['history']]) / 1000
                svf.fold_band(ax, steps, [[at(r, k, metric) for r in rs]
                                          for k in range(len(steps))], color)
            for r in folds(runs, 'none', n):
                ax.plot(r['history'][r['best']]['step'] / 1000, at(r, r['best'], metric),
                        ls='none', marker=EARLY[2], ms=3.4, mfc='white', mec=svf.NONE_COLOR,
                        mew=0.8, zorder=4)
            if row == 0:
                ax.set_title(svf.subjects(n))
            if col == 0:
                ax.set_ylabel(ylabel)
            svf.grid(ax, 'y')
    axes[0, 0].set_xlim(0, 41)
    fig.supxlabel('Training steps [thousands]', y=0.0, fontsize=7.5)
    legend_above(fig, entries(plt, markers=False)
                 + [plt.Line2D([], [], ls='none', marker=EARLY[2], ms=3.4, mfc='white',
                               mec=svf.NONE_COLOR, mew=0.8, label=EARLY[0])], pad=0.05)
    svf.save(fig, out, 'chbh_training')
    plt.close(fig)


FINE = 10                                    # display points per voxel (1 mm)
#: every metabolite of the basis and the totals, as ratios to total creatine
EVERY = {**RATIOS, **{n: (n,) for n in ('NAA', 'NAAG', 'Glu', 'Gln', 'GPC', 'PCh', 'GABA', 'Asp',
                                         'Asc', 'Gly', 'Lac', 'PE', 'Scyllo', 'Tau')}}


def run_path(grid_dir, variant, n, fold):
    path, = glob.glob(os.path.join(grid_dir, variant, 'runs', f'*__n{n}__f{fold}__s0'))
    return path


def held_out(run_dir, which):
    """A run's held-out voxels (V, 3) and their ratios *which* (V, runs, len(which)) by its
    last weights."""
    with open(os.path.join(run_dir, 'result.json')) as f:
        cfg = json.load(f)['config']
    model = svs.SignalModel(load_basis(cfg['basis_dir']), 'A')
    net = svs.QuantNet(model, width=cfg['width'], depth=cfg['depth'],
                       activation=cfg['activation'], dropout=cfg['dropout'])
    net.load_state_dict(torch.load(os.path.join(run_dir, 'final.pt'), map_location='cpu'))
    voxels = np.load(os.path.join(run_dir, 'predictions.npz'))['voxels']
    xs = []
    for subject in np.unique(voxels[:, 0]):
        fid = scan_grid(subject, cfg['data_dir'])
        i, j = voxels[voxels[:, 0] == subject, 1:].T
        xs.append(torch.stack([svs.to_network(run[i, j]) for run in fid], dim=1))
    return voxels, predict(net, model, torch.cat(xs), which)


def scan_grid(subject, data_dir=DATA_DIR):
    """A subject's three runs on the grid, (runs, 16, 16, T)."""
    scans, _ = load_scans([f'sub-{subject:02d}'], data_dir)
    return to_grid(torch.as_tensor(np.stack([np.asarray(s[:]) for s in scans])))


def anatomy(subject, data_dir=DATA_DIR, slab=5):
    """The T1-weighted image under a subject's MRSI slice on the grid's axes, "FINE" points per
    voxel, averaged over *slab* depths of the slice."""
    import nibabel as nib
    from scipy.ndimage import map_coordinates

    root = f'{data_dir}/sub-{subject:02d}'
    t1 = nib.load(f'{root}/anat/sub-{subject:02d}_T1w.nii.gz')
    grid = nib.load(f'{root}/mrs/sub-{subject:02d}_run-1_mrsi.nii.gz').affine
    u = (np.arange(16 * FINE) + 0.5) / FINE - 0.5
    at = np.stack(np.meshgrid(u, u, np.linspace(-0.4, 0.4, slab), indexing='ij'))
    world = grid @ np.concatenate([at, np.ones_like(at[:1])]).reshape(4, -1)
    image = map_coordinates(np.asarray(t1.dataobj, np.float32),
                            (np.linalg.inv(t1.affine) @ world)[:3], order=1)
    return image.reshape(at.shape[1:]).mean(-1)


def draw_anatomy(ax, t1, voxels):
    """The anatomy around *voxels* (V, 2), anterior up, the subject's right on the left."""
    ax.imshow(t1.T, cmap='gray', extent=(-0.5, 15.5, 15.5, -0.5),
              vmax=np.percentile(t1, 99.5), interpolation='bilinear')
    (i0, j0), (i1, j1) = voxels.min(0) - 2.5, voxels.max(0) + 2.5
    ax.set_xlim(i0, i1)
    ax.set_ylim(j1, j0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_map(ax, voxels, values, lo, hi, cmap='magma'):
    """Voxel values over the anatomy, interpolated between the voxels' centres for display."""
    from scipy.ndimage import zoom

    image, filled = np.zeros((16, 16)), np.zeros((16, 16))
    image[voxels[:, 0], voxels[:, 1]], filled[voxels[:, 0], voxels[:, 1]] = values, 1.0
    fine = lambda a: zoom(a, FINE, order=1, mode='nearest', grid_mode=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        shown = np.where(np.kron(filled, np.ones((FINE, FINE))) > 0,
                         fine(image) / fine(filled), np.nan)
    return ax.imshow(shown.T, cmap=cmap, vmin=lo, vmax=hi, extent=(-0.5, 15.5, 15.5, -0.5),
                     alpha=0.9, interpolation='nearest')


def fig_maps(grid_dir, fsl_dir, n, out, fold=0, run=0):
    """
    The ratio maps of fold *fold*'s first held-out subject in one run over its anatomy: FSL-MRS
    and the networks trained on *n* subjects (last step), one row per ratio on FSL-MRS' range,
    in the voxels FSL-MRS fitted a total creatine in in every run.
    """
    plt = svf.paper_style()
    maps = {}
    for variant, text, color, _ in GRID_NETS:
        pred = np.load(os.path.join(run_path(grid_dir, variant, n, fold), 'predictions.npz'))
        maps[text] = pred['ratios'][:, run]
    voxels = pred['voxels']
    fsl = fsl_ratios(voxels, fsl_dir)
    maps = {FSL[0]: fsl[:, run], **maps}
    subject = voxels[:, 0].min()
    here = (voxels[:, 0] == subject) & np.isfinite(fsl).all((1, 2))
    t1 = anatomy(subject)
    fig, axes = plt.subplots(len(RATIOS), len(maps), figsize=(svf.COL2, 8.2),
                             gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for r, key in enumerate(RATIOS):
        lo, hi = np.percentile(maps[FSL[0]][here, r], [2, 98])
        for c, (text, m) in enumerate(maps.items()):
            draw_anatomy(axes[r, c], t1, voxels[here, 1:])
            im = draw_map(axes[r, c], voxels[here, 1:], m[here, r], lo, hi)
            if r == 0:
                axes[r, c].set_title(text)
        axes[r, 0].set_ylabel(f'{svf.label(key)} / tCr')
        fig.colorbar(im, ax=axes[r].tolist(), fraction=0.02, pad=0.012, extend='both')
    svf.save(fig, out, f'chbh_maps_n{n}')
    plt.close(fig)


def fig_atlas(grid_dir, fsl_dir, n, out, variant='spatial', fold=0, run=0):
    """
    Twelve single metabolites' maps (ratios to total creatine) of fold *fold*'s first held-out
    subject in one run over its anatomy: FSL-MRS above the network trained on *n* subjects with
    *variant*, each metabolite on FSL-MRS' range.
    """
    plt = svf.paper_style()
    which = {k: EVERY[k] for k in ('NAA', 'NAAG', 'Glu', 'Gln', 'GPC', 'PCh',
                                   'GABA', 'Asp', 'Tau', 'PE', 'Lac', 'Scyllo')}
    text = next(t for v, t, _, _ in GRID_NETS if v == variant)
    voxels, net = held_out(run_path(grid_dir, variant, n, fold), which)
    fsl = fsl_ratios(voxels, fsl_dir, which)
    maps = {FSL[0]: fsl[:, run], text: net[:, run]}
    subject = voxels[:, 0].min()
    here = (voxels[:, 0] == subject) & np.isfinite(fsl).all((1, 2))
    t1 = anatomy(subject)
    per = len(which) // 2
    fig, axes = plt.subplots(6, per, figsize=(svf.COL2, 5.9),
                             gridspec_kw=dict(wspace=0.03, hspace=0.05,
                                              height_ratios=(1, 1, 0.6) * 2))
    for k, key in enumerate(which):
        block, c = 3 * (k // per), k % per
        lo, hi = np.percentile(maps[FSL[0]][here, k], [2, 98])
        for r, name in enumerate(maps):
            ax = axes[block + r, c]
            draw_anatomy(ax, t1, voxels[here, 1:])
            im = draw_map(ax, voxels[here, 1:], maps[name][here, k], lo, hi)
            if c == 0:
                ax.set_ylabel(name.replace(' ', '\n'))
        axes[block, c].set_title(f'{svf.label(key)} / tCr')
        axes[block + 2, c].axis('off')
        bar = fig.colorbar(im, ax=axes[block + 2, c], location='top', fraction=0.35, pad=0.0,
                           aspect=14, extend='both', ticks=[lo, hi])
        bar.ax.xaxis.set_ticks_position('bottom')
        bar.ax.set_xticklabels([svf.num(lo), svf.num(hi)])
        for tick, side in zip(bar.ax.get_xticklabels(), ('left', 'right')):
            tick.set_ha(side)
    svf.save(fig, out, f'chbh_atlas_n{n}')
    plt.close(fig)


def fig_spectra(grid_dir, fsl_dir, out, fold=0, run=0, window=svs.PPM_WINDOW):
    """The magnitude spectra of fold *fold*'s first held-out subject in one run, each in its
    voxel over the anatomy, with FSL-MRS' tNAA / tCr map beside them."""
    plt = svf.paper_style()
    voxels = np.load(os.path.join(run_path(grid_dir, 'none', 1, fold), 'predictions.npz'))['voxels']
    subject = voxels[:, 0].min()
    voxels = voxels[voxels[:, 0] == subject]
    fid = scan_grid(subject)[run]
    ppm = load_basis().ppm
    band = (ppm >= window[0]) & (ppm <= window[1])
    spec = torch.fft.fft(fid, dim=-1).abs().numpy()[voxels[:, 1], voxels[:, 2]][:, band]
    order = np.argsort(-ppm[band])
    t1 = anatomy(subject)
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 3.5), gridspec_kw=dict(wspace=0.04))
    for ax in axes:
        draw_anatomy(ax, t1, voxels[:, 1:])
    x = np.linspace(-0.44, 0.44, band.sum())
    for (_, i, j), row in zip(voxels, spec / spec.max()):
        axes[0].plot(i + x, j + 0.44 - 0.86 * row[order], color='#FFD54F', lw=0.45)
        axes[0].add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, ec='white',
                                        lw=0.25, alpha=0.5))
    axes[0].set_title(f'Magnitude spectra, {window[1]:g} to {window[0]:g} ppm')
    fsl = fsl_ratios(voxels, fsl_dir)
    tnaa, ok = fsl[:, run, 0], np.isfinite(fsl).all((1, 2))
    im = draw_map(axes[1], voxels[ok, 1:], tnaa[ok], *np.percentile(tnaa[ok], [2, 98]))
    axes[1].set_title('tNAA / tCr, FSL-MRS')
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.012, extend='both')
    svf.save(fig, out, 'chbh_spectra')
    plt.close(fig)


def fig_augmented(out, subject=1, run=0, voxel=(8, 8), seed=3):
    """
    What the grid's transforms do to a scan: the NAA peak's height in every voxel as acquired
    and after one draw of all transforms, read by sinc and by linear interpolation, and under
    each the spectrum of *voxel*; the noise is the spectra's standard deviation below
    "PPM_NOISE" (median over the voxels) against the scan's.
    """
    from augmentrum import Augmentrum

    plt = svf.paper_style()
    scans, _ = load_scans([f'sub-{subject:02d}'])
    ppm = load_basis().ppm
    naa, quiet = (ppm > svs.PPM_NAA[0]) & (ppm < svs.PPM_NAA[1]), ppm < PPM_NOISE
    shown = (ppm >= svs.PPM_WINDOW[0]) & (ppm <= svs.PPM_WINDOW[1])
    spectra = {'As acquired': torch.fft.fft(scan_grid(subject)[run], dim=-1)}
    for text, interpolation in (('Sinc interpolation', 'sinc'), ('Linear interpolation', 'linear')):
        spatial = dict(SPATIAL['spatial_augmentations'], prob=1.0, interpolation=interpolation)
        aug = Augmentrum(
            data=scans[run:run + 1], split_indices={'train': [0]},
            pipelines={'train': [{'spatial_augmentations': spatial}, 'tap:grid']},
            modes={'train': 'on-the-fly'}, outputs={'train': ('data', 'grid')}, batch_size=1,
            device='cpu', seed=seed, volatile=True)
        spectra[text] = torch.fft.fft(to_grid(next(iter(aug.dataloader(split='train')))[0])[0],
                                      dim=-1)
    colors = (svf.NONE_COLOR, svf.AUGMENTRUM, FSL[1])
    noise = {k: float(v[..., quiet].real.std(-1).median()) for k, v in spectra.items()}
    top = float(spectra['As acquired'].abs()[..., naa].amax(-1).quantile(0.99))
    fig, axes = plt.subplots(2, 3, figsize=(svf.COL2, 4.3),
                             gridspec_kw=dict(wspace=0.08, hspace=0.06, height_ratios=(2.2, 1)))
    for c, ((text, spec), color) in enumerate(zip(spectra.items(), colors)):
        ax = axes[0, c]
        im = ax.imshow(spec.abs()[..., naa].amax(-1).numpy().T / top, cmap='magma', vmin=0, vmax=1)
        ax.add_patch(plt.Rectangle((voxel[0] - 0.5, voxel[1] - 0.5), 1, 1, fill=False,
                                   ec='white', lw=0.9))
        ax.set_title(text)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax = axes[1, c]
        ax.plot(ppm[shown], spec[voxel].abs().numpy()[shown] / top, color=color, lw=0.9)
        ax.set_xlim(svs.PPM_WINDOW[1], svs.PPM_WINDOW[0])
        ax.set_ylim(0, 1.25 * float(spectra['As acquired'][voxel].abs()[shown].max()) / top)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Chemical shift [ppm]')
        ax.text(0.02, 0.95, f"Noise {100 * noise[text] / noise['As acquired']:.0f} %",
                transform=ax.transAxes, ha='left', va='top')
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.012, extend='max',
                 label='NAA peak height, relative')
    svf.save(fig, f'{out}/gallery', 'interpolation')
    plt.close(fig)


def fig_repeatability(grid_dir, fsl_dir, n, out, variant='spatial'):
    """Run 2 against run 1 of every ratio in the held-out voxels of all folds: FSL-MRS above,
    the network trained on *n* subjects below, each with its ICC over the three runs (mean over
    the folds)."""
    plt = svf.paper_style()
    text, color = next((t, c) for v, t, c, _ in GRID_NETS if v == variant)
    net, fsl = [], []
    for fold in FOLDS:
        pred = np.load(os.path.join(run_path(grid_dir, variant, n, fold), 'predictions.npz'))
        f = fsl_ratios(pred['voxels'], fsl_dir)
        ok = np.isfinite(f).all((1, 2))
        net.append(pred['ratios'][ok])
        fsl.append(f[ok])
    fig, axes = plt.subplots(2, len(RATIOS), figsize=(svf.COL2, 3.1),
                             gridspec_kw=dict(wspace=0.32, hspace=0.1))
    for row, (name, c, folds_) in enumerate(((FSL[0], FSL[1], fsl),
                                             (text, color, net))):
        for col, key in enumerate(RATIOS):
            ax, v = axes[row, col], np.concatenate(folds_)[..., col]
            lo, hi = np.percentile(np.concatenate(fsl + net)[..., col], [0.5, 99.5])
            ax.plot([lo, hi], [lo, hi], color=svf.INK_LIGHT, lw=0.7, zorder=1)
            ax.scatter(v[:, 0], v[:, 1], s=2.2, color=c, alpha=0.45, linewidths=0, zorder=2,
                       rasterized=True)
            icc = np.mean([scores(f)[f'icc_{key}'] for f in folds_])
            ax.text(0.05, 0.95, f'ICC {icc:.2f}', transform=ax.transAxes, ha='left', va='top')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect('equal')
            ax.tick_params(labelbottom=row == 1)
            if row == 0:
                ax.set_title(f'{svf.label(key)} / tCr')
        axes[row, 0].set_ylabel(f'{name}\nrun 2')
    fig.supxlabel('Run 1', y=0.02, fontsize=7.5)
    svf.save(fig, out, f'chbh_repeatability_n{n}')
    plt.close(fig)


def fig_agreement(grid_dir, fsl_dir, n, out):
    """Each network trained on *n* subjects against FSL-MRS in the held-out voxels of all folds
    and runs, ratio by ratio: Pearson's r and the mean difference as a share of FSL-MRS' mean."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(GRID_NETS), len(RATIOS), figsize=(svf.COL2, 4.4),
                             gridspec_kw=dict(wspace=0.45, hspace=0.1))
    for row, (variant, text, color, _) in enumerate(GRID_NETS):
        net, fsl = [], []
        for fold in FOLDS:
            pred = np.load(os.path.join(run_path(grid_dir, variant, n, fold), 'predictions.npz'))
            f = fsl_ratios(pred['voxels'], fsl_dir)
            ok = np.isfinite(f).all((1, 2))
            net.append(pred['ratios'][ok].reshape(-1, len(RATIOS)))
            fsl.append(f[ok].reshape(-1, len(RATIOS)))
        net, fsl = np.concatenate(net), np.concatenate(fsl)
        for col, key in enumerate(RATIOS):
            ax, x, y = axes[row, col], fsl[:, col], net[:, col]
            lo, hi = np.percentile(x, [0.5, 99.5])
            ax.plot([lo, hi], [lo, hi], color=svf.INK_LIGHT, lw=0.7, zorder=1)
            ax.scatter(x, y, s=1.6, color=color, alpha=0.3, linewidths=0, zorder=2,
                       rasterized=True)
            bias = f'{round(100 * (y - x).mean() / x.mean()):+d} %'.replace('-', '−')
            ax.text(0.05, 0.95, f'r {svf.num(np.corrcoef(x, y)[0, 1])}\n{bias}',
                    transform=ax.transAxes, ha='left', va='top', linespacing=1.1,
                    bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1.0))
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect('equal')
            ax.tick_params(labelbottom=row == len(GRID_NETS) - 1)
            if row == 0:
                ax.set_title(f'{svf.label(key)} / tCr')
        axes[row, 0].set_ylabel(text.replace(' ', '\n', 1))
    fig.supxlabel('FSL-MRS', y=0.03, fontsize=7.5)
    svf.save(fig, out, f'chbh_agreement_n{n}')
    plt.close(fig)


def fig_metabolites(grid_dir, fsl_dir, n, out):
    """The held-out repeatability of every metabolite's ratio to total creatine, FSL-MRS and
    the networks trained on *n* subjects: mean +- SE over the folds, ordered by FSL-MRS'."""
    plt = svf.paper_style()
    icc = {}
    for fold in FOLDS:
        for variant, text, _, _ in GRID_NETS:
            voxels, r = held_out(run_path(grid_dir, variant, n, fold), EVERY)
            f = fsl_ratios(voxels, fsl_dir, EVERY)
            ok = np.isfinite(f).all((1, 2))
            icc.setdefault(text, []).append([scores(r[ok], EVERY)[f'icc_{k}'] for k in EVERY])
        icc.setdefault(FSL[0], []).append([scores(f[ok], EVERY)[f'icc_{k}'] for k in EVERY])
    order = np.argsort(np.mean(icc[FSL[0]], 0))
    fig, ax = plt.subplots(figsize=(svf.COL1 * 1.25, 4.4))
    rows = [(FSL[0], FSL[1], 'D')] + [(text, color, marker) for _, text, color, marker in GRID_NETS]
    for (text, color, marker), dy in zip(rows, (0.27, 0.09, -0.09, -0.27)):
        m, se = np.mean(icc[text], 0)[order], np.std(icc[text], 0, ddof=1)[order] / 2
        ax.errorbar(m, np.arange(len(order)) + dy, xerr=se, fmt=marker, color=color, ms=3.4,
                    mec='white', mew=0.4, elinewidth=0.9, label=text)
    ax.set_yticks(range(len(order)), [svf.label(list(EVERY)[i]) for i in order])
    for y in range(len(order)):
        if y % 2:
            ax.axhspan(y - 0.5, y + 0.5, color='#F2F2F2', zorder=0)
    ax.axvline(0, color=svf.INK_LIGHT, lw=0.7, zorder=1)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlabel('Repeatability of the ratio to tCr, ICC')
    svf.grid(ax, 'x')
    ax.legend(loc='upper left')
    svf.save(fig, out, f'chbh_metabolites_n{n}')
    plt.close(fig)


#: the grid's sub-voxel shift alone (its 'shift' variant, which also takes the flips out)
SHIFT = dict(SPATIAL['spatial_augmentations'], max_z_angle_deg=0.0, zoom_min=1.0, zoom_max=1.0,
             shear_max=0.0)
#: the gallery's rows, each transform alone at *s* times its largest size in the grid:
#: (name, the transform's entries, its size as the panel names it)
GALLERY = (
    ('Sub-voxel shift', lambda s: dict(do_translate=True, tx=0.05 * s),
     lambda s: f'{0.4 * s:g} voxels'),
    ('Rotation', lambda s: dict(do_z_rot=True, z_angle_deg=15.0 * s), lambda s: f'{15 * s:g}°'),
    ('Zoom', lambda s: dict(do_zoom=True, zoom_xyz=(1 / (1 + 0.1 * s),) * 2 + (1.0,)),
     lambda s: f'{1 + 0.1 * s:g}×'),
    ('Shear', lambda s: dict(do_shear=True, shear_xy=(0.05 * s, 0.0)), lambda s: f'{0.05 * s:g}'))
STRENGTHS = (('Weak', 0.5), ('Medium', 1.0), ('Strong', 2.0))
SUBJECT_COLORS = ('#332288', '#88CCEE', '#44AA99', '#117733', '#999933', '#DDCC77', '#CC6677',
                  '#882255')


def warp(fid, entries, interpolation='sinc'):
    """A scan (X, Y, T) after one transform, *entries* being what it sets in an idle draw."""
    from augmentrum.augmentation.spatial_augmentations import SpatialAugmentations

    aug = SpatialAugmentations(dim=3, prob=0.0, interpolation=interpolation, allow_rot90=False)
    spec = dict(aug.sample_augmentations(1)[0], **entries)
    return aug.apply(fid[None, :, :, None, :], aug_spec_list=[spec])[0][0, :, :, 0]


def draws(fid, ranges, count, seed=0, scale=1.0):
    """*count* draws of a scan (X, Y, T) through the grid's transforms *ranges*, their sizes
    times *scale*; "SHIFT" without the flips the module draws, as its runs train."""
    from augmentrum.augmentation.spatial_augmentations import SpatialAugmentations

    flips = {} if ranges is not SHIFT else dict(do_flip=False, flip_x=False, flip_y=False,
                                                flip_z=False)
    ranges = dict(ranges, translation_frac=scale * ranges['translation_frac'],
                  max_z_angle_deg=scale * ranges['max_z_angle_deg'],
                  zoom_min=1 + scale * (ranges['zoom_min'] - 1),
                  zoom_max=1 + scale * (ranges['zoom_max'] - 1),
                  shear_max=scale * ranges['shear_max'])
    aug, rng = SpatialAugmentations(**ranges), np.random.default_rng(seed)
    return [aug.apply(fid[None, :, :, None, :], aug_spec_list=[
                dict(aug.sample_augmentations(1, rng=rng)[0], **flips)])[0][0, :, :, 0]
            for _ in range(count)]


def strong(fid, ppm):
    """The voxels (..., X, Y) of scans (..., X, Y, T) with an NAA peak above the noise, as the
    training keeps them."""
    spec = torch.fft.fft(fid, dim=-1).abs()
    naa, quiet = (ppm > svs.PPM_NAA[0]) & (ppm < svs.PPM_NAA[1]), ppm < PPM_NOISE
    return (spec[..., naa].amax(-1) > SNR_MIN * spec[..., quiet].std(-1)).numpy()


def features(fid, ppm):
    """Voxel FIDs (V, T) as the embedding reads them: the magnitude spectrum in the fit window
    over its norm."""
    band = (ppm >= svs.PPM_WINDOW[0]) & (ppm <= svs.PPM_WINDOW[1])
    spec = torch.fft.fft(fid, dim=-1).abs().numpy()[:, band]
    return spec / np.linalg.norm(spec, axis=1, keepdims=True)


def embed(x, perplexity=30):
    from sklearn.manifold import TSNE

    return TSNE(perplexity=perplexity, init='pca', random_state=0).fit_transform(x)


def cloud(ax, xy, color, label, measured=False, **kw):
    """Spectra in the embedding: augmented draws filled in their colour, measured voxels as
    rings on top."""
    kw = dict(dict(s=13 if measured else 8, facecolor='none' if measured else color,
                   edgecolor=svf.INK, linewidths=0.7 if measured else 0.25,
                   zorder=3 if measured else 2, label=label, rasterized=True), **kw)
    return ax.scatter(*xy.T, **kw)


def embedding_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_box_aspect(1)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.set_xlabel('t-SNE 1')
    np.ravel(axes)[0].set_ylabel('t-SNE 2')


def fig_gallery(out, subject=1, run=0, voxel=(8, 8)):
    """
    Each of the grid's transforms alone and all four together at half, once and twice their
    largest size in the grid: the NAA peak's height in every voxel and, beside the maps, the
    spectrum of *voxel* as acquired and at the three sizes, stacked in the columns' order.
    """
    plt = svf.paper_style()
    fid = scan_grid(subject)[run]
    ppm = load_basis().ppm
    naa = (ppm > svs.PPM_NAA[0]) & (ppm < svs.PPM_NAA[1])
    shown = np.flatnonzero((ppm >= svs.PPM_WINDOW[0]) & (ppm <= svs.PPM_WINDOW[1]))
    shown = shown[np.argsort(ppm[shown])]
    height = lambda f: torch.fft.fft(f, dim=-1).abs()[..., naa].amax(-1).numpy()
    top = np.quantile(height(fid), 0.99)
    rows = GALLERY + (('All four', lambda s: {k: v for _, entries, _ in GALLERY
                                              for k, v in entries(s).items()}, None),)
    names = ('As acquired',) + tuple(text for text, _ in STRENGTHS)
    fig, axes = plt.subplots(len(rows), 5, figsize=(svf.COL2, 1.22 * len(rows)),
                             gridspec_kw=dict(wspace=0.05, hspace=0.08,
                                              width_ratios=(1, 1, 1, 1, 2.2)))
    for r, (name, entries, size) in enumerate(rows):
        scans = [fid] + [warp(fid, entries(s)) for _, s in STRENGTHS]
        for c, scan in enumerate(scans):
            ax = axes[r, c]
            im = ax.imshow(height(scan).T / top, cmap='magma', vmin=0, vmax=1)
            ax.add_patch(plt.Rectangle((voxel[0] - 0.5, voxel[1] - 0.5), 1, 1, fill=False,
                                       ec='white', lw=0.8))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(names[c])
            if c and size:
                ax.text(0.04, 0.04, size(STRENGTHS[c - 1][1]), transform=ax.transAxes,
                        color='white')
        axes[r, 0].set_ylabel(name)
        ax = axes[r, 4]
        peak = float(torch.fft.fft(fid[voxel], dim=-1).abs()[shown].max())
        for k, scan in enumerate(scans):
            ax.plot(ppm[shown], 0.5 * k + torch.fft.fft(scan[voxel], dim=-1).abs().numpy()[shown]
                    / peak, color=svf.AUGMENTRUM if k else svf.NONE_COLOR, lw=0.8)
            if r == 0:
                ax.text(0.55, 0.5 * k + 0.14, names[k], ha='right', va='bottom')
        ax.set_xlim(svs.PPM_WINDOW[1], svs.PPM_WINDOW[0])
        ax.set_ylim(-0.05, 2.7)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.tick_params(labelbottom=r == len(rows) - 1)
    axes[0, 4].set_title('Marked voxel')
    axes[-1, 4].set_xlabel('Chemical shift [ppm]')
    lo, hi = axes[-1, 0].get_position(), axes[-1, 3].get_position()
    fig.colorbar(im, cax=fig.add_axes([lo.x0, lo.y0 - 0.03, hi.x1 - lo.x0, 0.012]),
                 orientation='horizontal', label='NAA peak height, relative')
    svf.save(fig, f'{out}/gallery', 'transforms')
    plt.close(fig)


def fig_noise(out, subject=1, run=0):
    """
    The noise a transform keeps, sinc against linear interpolation: the spectra's standard
    deviation below "PPM_NOISE" (median over the voxels) against the scan's as acquired, over
    the size of a shift and of a rotation; dotted, the largest size in the grid.
    """
    plt = svf.paper_style()
    fid = scan_grid(subject)[run]
    quiet = load_basis().ppm < PPM_NOISE
    noise = lambda f: float(torch.fft.fft(f, dim=-1)[..., quiet].real.std(-1).median())
    sweeps = (('Shift [voxels]', np.linspace(0, 1, 21), 0.4,
               lambda v: dict(do_translate=True, tx=v / 8)),
              ('Rotation [°]', np.linspace(0, 30, 16), 15.0,
               lambda v: dict(do_z_rot=True, z_angle_deg=v)))
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 2.4), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, (xlabel, sizes, largest, entries) in zip(axes, sweeps):
        for text, interpolation, color, marker in (('Sinc interpolation', 'sinc', svf.AUGMENTRUM, 'o'),
                                                   ('Linear interpolation', 'linear', FSL[1], 's')):
            ax.plot(sizes, [100 * noise(warp(fid, entries(v), interpolation)) / noise(fid)
                            for v in sizes], '-', marker=marker, color=color, ms=3, lw=1.2,
                    mec='white', mew=0.4, label=text)
        ax.axvline(largest, color=svf.INK_LIGHT, lw=0.9, ls=':', label="Grid's largest")
        ax.set_xlabel(xlabel)
        svf.grid(ax, 'y')
    axes[0].set_ylabel('Noise kept [%]')
    axes[0].set_ylim(0, 108)
    axes[1].legend(loc='lower right')
    svf.save(fig, f'{out}/gallery', 'interpolation_noise')
    plt.close(fig)


def scan_voxels(subject, ppm, runs=RUNS):
    """A subject's voxels with an NAA peak above the noise in every run: their FIDs (V, runs, T)
    and grid positions (V, 2)."""
    fid = scan_grid(subject)
    ok = strong(fid, ppm).all(0)
    return fid[:, ok].transpose(0, 1)[:, [r - 1 for r in runs]], np.argwhere(ok)


def drawn(fid, ppm, ranges, count, seed=0, scale=1.0):
    """The usable voxels' features of *count* draws of a scan (X, Y, T)."""
    return np.concatenate([features(d[strong(d, ppm)], ppm)
                           for d in draws(fid, ranges, count, seed, scale)])


def fig_tsne_augmented(out, subject=1, run=0, count=4):
    """One scan's voxel spectra and *count* draws of it through each of the grid's two
    augmentations, in one embedding."""
    plt = svf.paper_style()
    ppm = load_basis().ppm
    fid = scan_grid(subject)[run]
    sets = [features(fid[strong(fid, ppm)], ppm)] + [
        drawn(fid, ppm, ranges, count) for ranges in (SHIFT, SPATIAL['spatial_augmentations'])]
    xy = np.split(embed(np.concatenate(sets)), np.cumsum([len(x) for x in sets])[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 3.3), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.04))
    for ax, points, (_, text, color, _) in zip(axes, xy[1:], GRID_NETS[1:]):
        cloud(ax, points, color, 'Augmented')
        cloud(ax, xy[0], None, 'Unaugmented', measured=True)
        ax.set_title(text)
    embedding_axes(axes)
    legend_above(fig, [plt.Line2D([], [], ls='none', marker='o', ms=3.4, mfc='none', mec=svf.INK,
                                  mew=0.7, label='Unaugmented')]
                 + [plt.Line2D([], [], ls='none', marker='o', ms=3, mfc=color, mec=svf.INK,
                               mew=0.25, label=text) for _, text, color, _ in GRID_NETS[1:]],
                 pad=0.07)
    svf.save(fig, f'{out}/tsne', 'augmented')
    plt.close(fig)


def fig_tsne_scans(fsl_dir, out):
    """Every subject's voxel spectra of all runs in one embedding: by subject and by run
    ('subjects'), and by where and what the voxel is ('position': its distance from the grid's
    centre and FSL-MRS' tNAA and tCho ratios)."""
    plt = svf.paper_style()
    ppm = load_basis().ppm
    x, voxels = [], []
    for subject in range(1, len(SUBJECTS) + 1):
        fid, where = scan_voxels(subject, ppm)
        for r in range(len(RUNS)):
            x.append(features(fid[:, r], ppm))
            voxels.append(np.column_stack([np.full(len(where), subject), where,
                                           np.full(len(where), r)]))
    xy, voxels = embed(np.concatenate(x)), np.concatenate(voxels)
    order = np.random.default_rng(0).permutation(len(xy))
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 3.5), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.04))
    for ax, column, title, colors in ((axes[0], 0, 'Subject', SUBJECT_COLORS),
                                      (axes[1], 3, 'Run', (svf.NONE_COLOR, svf.BEST_SINGLE_COLOR,
                                                           svf.AUGMENTRUM))):
        values = np.unique(voxels[:, column])
        cloud(ax, xy[order], np.array(colors)[np.searchsorted(values, voxels[order, column])],
              None)
        ax.legend(handles=[plt.Line2D([], [], ls='none', marker='o', ms=4, mfc=c, mec=svf.INK,
                                      mew=0.3, label=str(v + (column == 3)))
                           for v, c in zip(values, colors)], title=title, loc='lower center',
                  bbox_to_anchor=(0.5, 1.01), ncol=len(values), handletextpad=0.1)
    embedding_axes(axes)
    svf.save(fig, f'{out}/tsne', 'subjects')
    plt.close(fig)

    ratios = fsl_ratios(voxels[:, :3], fsl_dir)[np.arange(len(voxels)), voxels[:, 3]]
    shades = (('Distance from the centre [voxels]', np.hypot(*(voxels[:, 1:3] - 7.5).T)),
              ('tNAA / tCr, FSL-MRS', ratios[:, 0]), ('tCho / tCr, FSL-MRS', ratios[:, 1]))
    fig, axes = plt.subplots(1, 3, figsize=(svf.COL2, 2.9), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.04))
    for ax, (label, value) in zip(axes, shades):
        ok = order[np.isfinite(value[order])]
        lo, hi = np.percentile(value[ok], [2, 98])
        points = cloud(ax, xy[ok], None, None, facecolor=None, c=value[ok], cmap='magma', vmin=lo,
                       vmax=hi)
        fig.colorbar(points, ax=ax, location='top', fraction=0.04, pad=0.02, aspect=30,
                     label=label)
    embedding_axes(axes)
    svf.save(fig, f'{out}/tsne', 'position')
    plt.close(fig)


def fig_tsne_coverage(out, fold=0, count=2):
    """The one training subject's voxel spectra of fold *fold* and the held-out subjects' in one
    embedding, without and with *count* draws of every training scan through the spatial
    transforms."""
    plt = svf.paper_style()
    ppm = load_basis().ppm
    train, held = fold_subjects(fold)
    fid = scan_grid(int(train[0][-2:]))
    sets = [np.concatenate([features(run[strong(run, ppm)], ppm) for run in fid]),
            np.concatenate([drawn(run, ppm, SPATIAL['spatial_augmentations'], count, seed)
                            for seed, run in enumerate(fid)]),
            np.concatenate([features(scan_voxels(int(s[-2:]), ppm)[0].flatten(0, 1), ppm)
                            for s in held])]
    train_xy, drawn_xy, held_xy = np.split(embed(np.concatenate(sets)),
                                           np.cumsum([len(x) for x in sets])[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 3.3), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.04))
    for ax, (_, text, color, _) in zip(axes, (GRID_NETS[0], GRID_NETS[2])):
        cloud(ax, held_xy, '#DDDDDD', 'Held-out subjects', zorder=1)
        if ax is axes[1]:
            cloud(ax, drawn_xy, color, 'Augmented')
        cloud(ax, train_xy, None, 'Training subject', measured=True)
        ax.set_title(text)
    embedding_axes(axes)
    legend_above(fig, axes[1].get_legend_handles_labels()[0], pad=0.07)
    svf.save(fig, f'{out}/tsne', 'coverage')
    plt.close(fig)


def fig_tsne_sweeps(out, subject=1, run=0, count=4):
    """One scan's voxel spectra and *count* draws through the spatial transforms: the embedding
    at four perplexities ('perplexity'), and with the transforms at half, once and twice their
    sizes in the grid ('strength')."""
    plt = svf.paper_style()
    ppm = load_basis().ppm
    fid = scan_grid(subject)[run]
    measured = features(fid[strong(fid, ppm)], ppm)
    color = svf.AUGMENTRUM

    augmented = drawn(fid, ppm, SPATIAL['spatial_augmentations'], count)
    perplexities = (5, 10, 30, 50)
    fig, axes = plt.subplots(1, len(perplexities), figsize=(svf.COL2, 2.0),
                             gridspec_kw=dict(wspace=0.06))
    for ax, perplexity in zip(axes, perplexities):
        xy = embed(np.concatenate([measured, augmented]), perplexity)
        cloud(ax, xy[len(measured):], color, 'Augmented', s=5)
        cloud(ax, xy[:len(measured)], None, 'Unaugmented', measured=True, s=8)
        ax.set_title(f'Perplexity {perplexity}')
    embedding_axes(axes)
    legend_above(fig, axes[0].get_legend_handles_labels()[0][::-1], pad=0.12)
    svf.save(fig, f'{out}/tsne', 'perplexity')
    plt.close(fig)

    sets = [measured] + [drawn(fid, ppm, SPATIAL['spatial_augmentations'], count, scale=s)
                         for _, s in STRENGTHS]
    xy = np.split(embed(np.concatenate(sets)), np.cumsum([len(x) for x in sets])[:-1])
    fig, axes = plt.subplots(1, len(STRENGTHS), figsize=(svf.COL2, 2.6), sharex=True,
                             sharey=True, gridspec_kw=dict(wspace=0.04))
    for ax, points, (text, _) in zip(axes, xy[1:], STRENGTHS):
        cloud(ax, points, color, 'Augmented')
        cloud(ax, xy[0], None, 'Unaugmented', measured=True)
        ax.set_title(text)
    embedding_axes(axes)
    legend_above(fig, axes[0].get_legend_handles_labels()[0][::-1], pad=0.09)
    svf.save(fig, f'{out}/tsne', 'strength')
    plt.close(fig)


def figures(args):
    """The spatial grid's figures."""
    runs, fsl = grid_runs(args.grid, args.fsl_dir)
    runs.update(grid_runs(args.loso, args.fsl_dir)[0])
    fig_subjects(runs, fsl, args.out)
    fig_gain(runs, args.out)
    fig_training(runs, args.out)
    fig_ratios(runs, fsl, args.out)
    for n in (1, 6):
        fig_maps(args.grid, args.fsl_dir, n, args.out)
    fig_atlas(args.grid, args.fsl_dir, 6, args.out)
    fig_spectra(args.grid, args.fsl_dir, args.out)
    fig_augmented(args.out)
    fig_repeatability(args.grid, args.fsl_dir, 6, args.out)
    fig_agreement(args.grid, args.fsl_dir, 6, args.out)
    fig_metabolites(args.grid, args.fsl_dir, 6, args.out)
    fig_gallery(args.out)
    fig_noise(args.out)
    fig_tsne_augmented(args.out)
    fig_tsne_scans(args.fsl_dir, args.out)
    fig_tsne_coverage(args.out)
    fig_tsne_sweeps(args.out)


#**********#
#   main   #
#**********#
def main(argv=None):
    ap = argparse.ArgumentParser(description='The augmentation ablation on in-vivo MRSI (CHBH).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for name, text in (('train', 'one run'), ('grid', 'every run, one after another')):
        p = sub.add_parser(name, help=text)
        if name == 'train':
            p.add_argument('--condition', required=True, choices=list(CONDITIONS))
            p.add_argument('--n-subjects', type=int, required=True, choices=range(1, 7))
            p.add_argument('--fold', type=int, required=True, choices=list(FOLDS))
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--max-steps', type=int, default=TRAIN['max_steps'])
        p.add_argument('--eval-every', type=int, default=TRAIN['eval_every'])
        p.add_argument('--batch', type=int, default=TRAIN['batch'], help='scans per step')
        p.add_argument('--data-dir', default=DATA_DIR, help='the BIDS root of Zenodo 7701228')
        p.add_argument('--basis-dir', default=BASIS_DIR, help='FSL-MRS JSON basis with its MM')
        p.add_argument('--testset', default=TESTSET, help="'testset' output")
        p.add_argument('--out', default=OUT)
        p.add_argument('--device', default=device)

    for name, text in (('rows', "the test set's row pool, fitted to the voxels"),
                       ('testset', "the test set, simulated from 'rows' output")):
        p = sub.add_parser(name, help=text)
        p.add_argument('--basis-dir', default=BASIS_DIR, help='FSL-MRS JSON basis with its MM')
        p.add_argument('--out', default=TESTSET_DIR)
        if name == 'rows':
            p.add_argument('--data-dir', default=DATA_DIR, help='the BIDS root of Zenodo 7701228')
            p.add_argument('--fsl-dir', default=FSL_DIR, help="fsl_mrsi's output folders")
            p.add_argument('--steps', type=int, default=5000, help="the fit's Adam steps")
        else:
            p.add_argument('--seed', type=int, default=0)
            p.add_argument('--n', type=int, default=1000)
            p.add_argument('--jitter', type=float, default=0.1)
            p.add_argument('--snr-jitter', type=float, default=0.05)
            p.add_argument('--tcr-ref', type=float, default=8.0)

    p = sub.add_parser('report', help="the runs' repeatability beside FSL-MRS'")
    p.add_argument('--out', default=OUT)
    p.add_argument('--fsl-dir', default=FSL_DIR, help="fsl_mrsi's output folders, one per scan")

    p = sub.add_parser('figures', help="the spatial grid's figures")
    p.add_argument('--grid', default=GRID_DIR, help="the spatial grid's output, one folder per "
                   'variant')
    p.add_argument('--loso', default=LOSO_DIR, help="the grid's 7-subject runs (grid.py --loso)")
    p.add_argument('--fsl-dir', default=FSL_DIR, help="fsl_mrsi's output folders, one per scan")
    p.add_argument('--out', default=FIGURES)

    args = ap.parse_args(argv)
    if args.cmd in ('report', 'rows', 'testset', 'figures'):
        return {'report': report, 'rows': rows, 'testset': testset,
                'figures': figures}[args.cmd](args)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    cfg = dict(TRAIN, **vars(args))
    if args.cmd == 'train':
        train(cfg)
    else:
        grid(argparse.Namespace(**cfg))


if __name__ == '__main__':
    sys.exit(main())
