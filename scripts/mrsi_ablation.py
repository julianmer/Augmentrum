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
def ratios(theta, names):
    """Concentrations (..., n) -> the "RATIOS" to total creatine (..., len(RATIOS))."""
    total = lambda parts: sum(theta[..., names.index(p)] for p in parts)
    return np.stack([total(parts) / total(TCR) for parts in RATIOS.values()], axis=-1)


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


def scores(r):
    """Ratios (V, runs, len(RATIOS)) -> {cv_<ratio>, icc_<ratio>, icc_mean}."""
    out = {}
    for i, key in enumerate(RATIOS):
        out[f'cv_{key}'], out[f'icc_{key}'] = repeatability(r[..., i])
    out['icc_mean'] = float(np.mean([out[f'icc_{key}'] for key in RATIOS]))
    return out


@torch.no_grad()
def predict(net, model, x):
    """Held-out voxels (V, runs, 2, T) -> their ratios (V, runs, len(RATIOS)), eval mode."""
    net.eval()
    theta = net.predict(x.flatten(0, 1))[:, model.layout['con']]
    net.train()
    return ratios(theta.reshape(*x.shape[:2], -1).double().cpu().numpy(), model.names)


def fsl_ratios(voxels, fsl_dir=FSL_DIR):
    """
    FSL-MRS' ratios at *voxels* (V, 3) in every run, (V, runs, len(RATIOS)); nan where its total
    creatine is not fitted to "FSL_CRLB_MAX" percent.
    """
    import nibabel as nib

    def read(subject, run, name):
        path = f'{fsl_dir}/sub-{subject:02d}_run-{run}/{name}.nii.gz'
        return np.asarray(nib.load(path).dataobj)[:, :, 0]

    total = lambda subject, run, parts: read(subject, run, 'concs/raw/' + '+'.join(parts))

    out = np.full((len(voxels), len(RUNS), len(RATIOS)), np.nan)
    for subject in np.unique(voxels[:, 0]):
        here = voxels[:, 0] == subject
        i, j = voxels[here, 1], voxels[here, 2]
        for r, run in enumerate(RUNS):
            tcr = total(subject, run, TCR)[i, j]
            crlb = read(subject, run, 'uncertainties/' + '+'.join(TCR) + '_sd')[i, j]
            fitted = (tcr > 0) & (crlb > 0) & (crlb < FSL_CRLB_MAX)
            for k, parts in enumerate(RATIOS.values()):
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
EARLY = ('No augmentation,\nstopped early', '#999999', 'v')
FSL = ('FSL-MRS', '#EE7733')
NOTE = 'Mean over the folds; band: ± standard error'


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


def against_subjects(ax, runs, fsl, metric, label_x):
    """The networks at their last step and no augmentation stopped early against the training
    subjects, FSL-MRS dashed where *metric* is a repeatability; labelled at *label_x*."""
    items = []
    for variant, text, color, marker in GRID_NETS + (('none', *EARLY),):
        early = text == EARLY[0]
        values = [[at(r, r['best'] if early else -1, metric) for r in folds(runs, variant, n)]
                  for n in SIZES]
        items.append((svf.fold_band(ax, SIZES, values, color, marker,
                                    lw=1.0 if early else 1.2), text, color))
    if metric != 'mosae':
        y = np.mean([scores(r)[metric] for r in fsl.values()])
        ax.axhline(y, color=FSL[1], lw=1.2, ls=svf.DASH, zorder=1)
        items.append((y, *FSL))
    if label_x is not None:
        lo, hi = ax.get_ylim()
        svf.side_labels(ax, items, label_x, 0.09 * (hi - lo), x_from=7.15)
    ax.set_xlim(0.7, 7.3)
    ax.set_xticks(SIZES)
    ax.set_xlabel('In-vivo training subjects')
    svf.grid(ax, 'y')


def fig_subjects(runs, fsl, out):
    """Test MOSAE and the held-out repeatability against the training subjects."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(svf.COL2, 2.6), gridspec_kw=dict(wspace=1.0))
    for ax, metric, ylabel in ((axes[0], 'mosae', 'Test MOSAE'),
                               (axes[1], 'icc_mean', 'Repeatability, mean ICC')):
        against_subjects(ax, runs, fsl, metric, 7.75)
        ax.set_ylabel(ylabel)
    axes[0].text(0.0, 1.03, NOTE + '; 7 subjects: eight folds, one subject held out each',
                 transform=axes[0].transAxes, ha='left', va='bottom', color=svf.REF_TEXT)
    svf.save(fig, out, 'chbh_subjects')
    plt.close(fig)


def fig_ratios(runs, fsl, out):
    """The held-out repeatability of every ratio against the training subjects."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, len(RATIOS), figsize=(svf.COL2, 2.1), sharey=True,
                             gridspec_kw=dict(wspace=0.25))
    for i, (ax, key) in enumerate(zip(axes, RATIOS)):
        against_subjects(ax, runs, fsl, f'icc_{key}', 7.75 if i == len(RATIOS) - 1 else None)
        ax.set_title(f'{svf.label(key)} / tCr')
        ax.set_xlabel('')
    fig.supxlabel('In-vivo training subjects', y=-0.04)
    axes[0].set_ylabel('Repeatability, ICC')
    axes[0].text(0.0, 1.16, NOTE, transform=axes[0].transAxes, ha='left', va='bottom',
                 color=svf.REF_TEXT)
    svf.save(fig, out, 'chbh_ratios')
    plt.close(fig)


def fig_gain(runs, out):
    """What each augmentation changes against no augmentation, fold by fold (the same held-out
    subjects), both at the last step: the folds as dots, their mean +- SE."""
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
                            mew=0.4, elinewidth=1.0, capsize=0, zorder=3,
                            label=text if n == SIZES[0] else None)
        ax.axhline(0, color=svf.NONE_COLOR, lw=0.9, zorder=1)
        ax.set_xlim(0.5, 7.5)
        ax.set_xticks(SIZES)
        ax.set_xlabel('In-vivo training subjects')
        ax.set_ylabel(ylabel)
        svf.grid(ax, 'y')
    axes[0].legend(loc='lower left', ncol=3, bbox_to_anchor=(0.0, 1.0), handletextpad=0.2,
                   columnspacing=1.0)
    axes[1].text(1.0, 1.03, 'Open: the folds; filled: their mean ± standard error',
                 transform=axes[1].transAxes, ha='right', va='bottom', color=svf.REF_TEXT)
    svf.save(fig, out, 'chbh_gain')
    plt.close(fig)


def fig_training(runs, out):
    """Test MOSAE and the held-out repeatability over training, one column per training-set
    size; no augmentation's evaluation of lowest held-out loss marked in every fold."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(2, len(SIZES), figsize=(svf.COL2, 3.8), sharex=True,
                             sharey='row', gridspec_kw=dict(wspace=0.12, hspace=0.12))
    for row, (metric, ylabel) in enumerate((('mosae', 'Test MOSAE'),
                                            ('icc_mean', 'Repeatability, mean ICC'))):
        for col, n in enumerate(SIZES):
            ax, items = axes[row, col], []
            for variant, text, color, _ in GRID_NETS:
                rs = folds(runs, variant, n)
                if not rs:
                    continue
                steps = np.array([h['step'] for h in rs[0]['history']]) / 1000
                values = [[at(r, k, metric) for r in rs] for k in range(len(steps))]
                items.append((svf.fold_band(ax, steps, values, color), text, color))
            for r in folds(runs, 'none', n):
                ax.plot(r['history'][r['best']]['step'] / 1000, at(r, r['best'], metric),
                        ls='none', marker=EARLY[2], ms=3.4, mfc='white', mec=svf.NONE_COLOR,
                        mew=0.8, zorder=4)
            if row == 0:
                ax.set_title(svf.subjects(n))
            if col == 0:
                ax.set_ylabel(ylabel)
            if col == len(SIZES) - 1:
                lo, hi = ax.get_ylim()
                svf.side_labels(ax, items, 44, 0.08 * (hi - lo))
            svf.grid(ax, 'y')
    axes[0, 0].set_xlim(0, 41)
    fig.supxlabel('Training steps [thousands]', y=0.0)
    axes[0, 0].text(0.0, 1.17, NOTE + '; open triangles: no augmentation at its lowest held-out '
                    'loss, each fold', transform=axes[0, 0].transAxes, ha='left', va='bottom',
                    color=svf.REF_TEXT)
    svf.save(fig, out, 'chbh_training')
    plt.close(fig)


def fig_maps(grid_dir, fsl_dir, n, out, fold=0, run=0):
    """
    The ratio maps of fold *fold*'s first held-out subject in one run: FSL-MRS and the networks
    trained on *n* subjects (last step), one row per ratio on FSL-MRS' range, the voxels FSL-MRS
    left without a total creatine fit blank in every map.
    """
    plt = svf.paper_style()
    maps = {}
    for variant, text, color, _ in GRID_NETS:
        path, = glob.glob(os.path.join(grid_dir, variant, 'runs', f'*__n{n}__f{fold}__s0',
                                       'predictions.npz'))
        pred = np.load(path)
        maps[text] = pred['ratios'][:, run]
    voxels = pred['voxels']
    maps = {FSL[0]: fsl_ratios(voxels, fsl_dir)[:, run], **maps}
    subject = voxels[:, 0].min()
    here = (voxels[:, 0] == subject) & np.isfinite(maps[FSL[0]]).all(1)
    colors = {FSL[0]: FSL[1], **{text: color for _, text, color, _ in GRID_NETS}}
    fig, axes = plt.subplots(len(RATIOS), len(maps), figsize=(svf.COL2 * 0.62, 5.6),
                             gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for r, key in enumerate(RATIOS):
        lo, hi = np.percentile(maps[FSL[0]][here, r], [2, 98])
        for c, (text, m) in enumerate(maps.items()):
            image = np.full((16, 16), np.nan)
            image[voxels[here, 1], voxels[here, 2]] = m[here, r]
            ax = axes[r, c]
            im = ax.imshow(image.T, cmap='magma', vmin=lo, vmax=hi, origin='lower')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(text.replace(' ', '\n', 1), color=colors[text], fontsize=7)
        axes[r, 0].set_ylabel(f'{svf.label(key)} / tCr')
        fig.colorbar(im, ax=axes[r].tolist(), fraction=0.03, pad=0.02)
    fig.suptitle(f'Held-out sub-{subject:02d}, run {run + 1}; networks trained on '
                 f'{svf.subjects(n)}', x=0.02, y=0.94, ha='left', fontsize=7,
                 color=svf.REF_TEXT)
    svf.save(fig, out, f'chbh_maps_n{n}')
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
