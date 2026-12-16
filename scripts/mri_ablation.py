####################################################################################################
#                                         mri_ablation.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-04                                                                              #
#                                                                                                  #
# Purpose: The augmentation ablation on MRI reconstruction: does Augmentrum help networks that     #
#          reconstruct undersampled brain scans (M4Raw, Zenodo 8056074: 0.3 T, 4 coils, T1w, T2w   #
#          and FLAIR) when subjects are scarce, as MRAugment (Fabian et al. 2021) does? Trains an  #
#          unrolled network and a U-Net on 1, 13 or all 128 training subjects without              #
#          augmentation, with MRAugment, with MRAugment's transforms read by Augmentrum's sinc     #
#          interpolation and with Augmentrum's own recipe, and scores their reconstructions of     #
#          the test subjects against the fully sampled scans.                                      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import argparse
import csv
import glob
import json
import math
import os
import time
import zlib

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from augmentrum.augmentation.spatial_augmentations import SpatialAugmentations

import svs_ablation as svs
import svs_figures as svf


#**************#
#   settings   #
#**************#
DATA_DIR = 'data/m4raw'
OUT = 'results/m4raw/ablation'
MORE = 'results/m4raw/ablation2'            # the second ablation: long, ladder and transforms

N_SUBJECTS = (1, 13, 128)                   # 1 %, 10 % and all of the training subjects
VAL_SUBJECTS = 3                            # of the 30 validation subjects, scored while training
#: acceleration -> the centre's share of the acquired lines, always kept (fastMRI's pairs)
CENTRE = {4: 0.08, 8: 0.04}

#: the networks and their learning rates: the end-to-end variational network (Sriram et al. 2020)
#: sized as MRAugment trained it, on 1 - SSIM, and fastMRI's U-Net baseline (Zbontar et al. 2018),
#: on the absolute error
MODELS = {'varnet': 3e-4, 'unet': 1e-3}
CASCADES, CHANS, SENS_CHANS, UNET_CHANS, POOLS = 12, 18, 8, 32, 4
CONDITIONS = ('none', 'mraugment', 'mraugment-sinc', 'augmentrum')
TRAIN = dict(batch=8, max_steps=20_000, eval_every=2000, workers=4)
POOL = 16                                   # scans whose slices a step's batch is drawn from

#: MRAugment's released multi-coil setting: a transform's weight times the strength is its
#: probability per slice, the strength rising to its value over the training; translation as
#: shares of the image's height and width, rotation and shearing in degrees. mraugment and
#: mraugment-sinc draw from it
MRAUGMENT = dict(strength=0.55, decay=5.0,
                 weights=dict(fliph=0.5, flipv=0.5, rot90=0.5, translation=1.0, rotation=0.5,
                              shearing=1.0, scaling=1.0),
                 translation=(0.125, 0.08), rotation=180.0, shearing=(15.0, 15.0), scaling=0.25)
#: mraugment-sinc: Augmentrum's module for the same affine, drawn here and not by the module,
#: read by sinc interpolation, which keeps the noise, where MRAugment blends the neighbouring pixels
SINC = dict(dim=2, prob=0.0, interpolation='sinc')
#: augmentrum: the module's own draws at the MRSI studies' sizes, each transform with probability
#: 1/2 per slice from the first step on (a translation_frac of 0.05 shifts by up to 2.5 % of the
#: field of view), read by sinc interpolation, zero beyond the image
SPATIAL = dict(SINC, prob=0.5, translation_frac=0.05, max_z_angle_deg=15.0,
               max_random_angle_deg=0.0, zoom_min=0.9, zoom_max=1.1, shear_max=0.05,
               allow_rot90=False)
#: the second ablation's conditions. only-<kind>: mraugment-sinc with one kind of MRAugment's
#: transforms left in
ONLY = {'only-flips': ('fliph', 'flipv'), 'only-quarters': ('rot90',),
        'only-translation': ('translation',), 'only-rotation': ('rotation',),
        'only-zoom': ('scaling',), 'only-shear': ('shearing',)}
#: the module's own recipe at twice and four times its sizes, and at MRAugment's (a translation
#: of 12.5 % of the field of view, a shear of tan 15 degrees) with quarter turns
RECIPES = {'augmentrum': SPATIAL,
           'augmentrum-x2': dict(SPATIAL, translation_frac=0.10, max_z_angle_deg=30.0,
                                 zoom_min=0.8, zoom_max=1.2, shear_max=0.10),
           'augmentrum-x4': dict(SPATIAL, translation_frac=0.20, max_z_angle_deg=60.0,
                                 zoom_min=0.6, zoom_max=1.4, shear_max=0.20),
           'augmentrum-wide': dict(SPATIAL, translation_frac=0.25, max_z_angle_deg=180.0,
                                   zoom_min=0.75, zoom_max=1.25, shear_max=0.27,
                                   allow_rot90=True)}


#**************#
#   the data   #
#**************#
def scans(split, data_dir=DATA_DIR):
    """The split's files by subject, {subject: [a path per contrast and repetition]}."""
    files = {}
    for path in sorted(glob.glob(f'{data_dir}/multicoil_{split}/*.h5')):
        files.setdefault(os.path.basename(path).split('_')[0], []).append(path)
    return files


def load_scan(path):
    """
    A scan's k-space (slices, coils, H, W) over its sum-of-squares image's maximum, and the
    phase-encoding lines it acquired, (first, last + 1): the lines outside are zero padding.
    """
    with h5py.File(path, 'r') as f:
        k = torch.from_numpy(f['kspace'][:] / float(f.attrs['max']))
    lines = k[0].abs().sum((0, 1)).nonzero()
    return k, (int(lines[0]), int(lines[-1]) + 1)


#**************************************************************************************************#
#                                           Class Scans                                            #
#**************************************************************************************************#
#                                                                                                  #
# The training scans in random order without end, a whole scan at a time.                          #
#                                                                                                  #
#**************************************************************************************************#
class Scans(torch.utils.data.IterableDataset):
    """The training scans in random order without end, a whole scan at a time."""

    def __init__(self, paths, seed):
        self.paths, self.seed = paths, seed

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            for i in rng.permutation(len(self.paths)):
                yield load_scan(self.paths[i])


def slices(loader, batch, rng):
    """
    Batches without end, (k-space (batch, coils, H, W), each slice's acquired lines), drawn from
    the slices of the last "POOL" scans read: a file is compressed across its slices, so scans
    are read whole.
    """
    pool = []
    for k, lines in loader:
        pool += [(s, lines) for s in k]
        while len(pool) >= POOL * len(k):
            drawn = sorted(rng.choice(len(pool), batch, replace=False), reverse=True)
            picked = [pool.pop(i) for i in drawn]
            yield torch.stack([s for s, _ in picked]), [l for _, l in picked]


def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm='ortho'),
                              dim=(-2, -1))


def ifft2c(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm='ortho'),
                              dim=(-2, -1))


def rss(x):
    """The sum-of-squares image (n, H, W) of coil images (n, coils, H, W)."""
    return x.abs().pow(2).sum(1).sqrt()


def line_mask(lines, width, acceleration, rng):
    """
    The phase-encoding lines kept of the acquired ones, and the centre among them, both (width,):
    the centre's share in the middle of k-space and, drawn at random, as many more as make the
    acceleration.
    """
    first, last = lines
    n = last - first
    n_centre = round(CENTRE[acceleration] * n)
    centre = np.zeros(width, bool)
    centre[(width - n_centre) // 2:][:n_centre] = True
    rest = np.flatnonzero(~centre[first:last]) + first
    mask = centre.copy()
    mask[rng.choice(rest, round(n / acceleration) - n_centre, replace=False)] = True
    return mask, centre


def measure(images, lines, acceleration, rng):
    """
    Coil images (n, coils, H, W) as an undersampled scan: their k-space on the kept lines, those
    lines and the centre's (n, 1, 1, W), and the fully sampled sum-of-squares image (n, H, W).
    """
    masks = [line_mask(l, images.shape[-1], acceleration, rng) for l in lines]
    mask, centre = (torch.from_numpy(np.stack(m)).to(images.device)[:, None, None]
                    for m in zip(*masks))
    return fft2c(images) * mask, mask, centre, rss(images)


#******************#
#   augmentation   #
#******************#
def affine_padding(h, w, angle, scale, shear):
    """MRAugment's reflection padding (left and right, top and bottom) for an affine's corners."""
    corners = torch.tensor([[-h / 2, -w / 2, 1.0], [-h / 2, w / 2, 1.0], [h / 2, w / 2, 1.0],
                            [h / 2, -w / 2, 1.0]]).T
    matrix = torch.tensor(TF._get_inverse_affine_matrix(
        [0.0, 0.0], -angle, [0, 0], scale, [-s for s in shear])).reshape(2, 3)
    both = torch.cat((matrix @ corners, corners[:2]), dim=1)
    box = both.amax(1) - both.amin(1)
    px = torch.clip(torch.floor((box[0] - h) / 2), min=0.0, max=h - 1)
    py = torch.clip(torch.floor((box[1] - w) / 2), min=0.0, max=w - 1)
    return int(py), int(px)


def draw(strength, rng, kinds=None):
    """
    A slice's transform as MRAugment draws it at an augmentation strength, in the order of its
    AugmentationPipeline.augment_image (github.com/z-fabian/MRAugment, MIT licence, copyright
    2021 Zalan Fabian) with the settings "MRAUGMENT": flips, quarter turns, a shift as shares of
    the height and width, and an affine's angle, shears (degrees) and scale. Given *kinds*, only
    those of its transforms.
    """
    cfg = MRAUGMENT
    applied = lambda name: ((kinds is None or name in kinds)
                            and rng.uniform() < cfg['weights'][name] * strength)
    t = dict(fliph=applied('fliph'), flipv=applied('flipv'))
    t['quarters'] = int(rng.integers(1, 4)) if applied('rot90') else 0
    t['shift'] = ([rng.uniform(-s, s) for s in cfg['translation']] if applied('translation')
                  else [0.0, 0.0])
    t['angle'] = rng.uniform(-cfg['rotation'], cfg['rotation']) if applied('rotation') else 0.0
    t['shear'] = ([rng.uniform(-s, s) for s in cfg['shearing']] if applied('shearing')
                  else [0.0, 0.0])
    t['scale'] = (rng.uniform(1 - cfg['scaling'], 1 + cfg['scaling']) if applied('scaling')
                  else 1.0)
    return t


def sinc_affine(spatial, im, t):
    """
    The affine of *t* on real and imaginary images (2, coils, H, W) by Augmentrum's module:
    torchvision's map from a point of the output to its place in the input, in shares of the
    axes' lengths, as the module's rotation, shears and zooms about the centre.
    """
    size = np.array(im.shape[-2:])
    affine = np.array(TF._get_inverse_affine_matrix(
        [0.0, 0.0], t['angle'], [0, 0], t['scale'], t['shear'])).reshape(2, 3)[::-1, 1::-1]
    affine = affine * size[None, :] / size[:, None]
    angle = math.atan2(affine[1, 0] - affine[0, 1], affine[0, 0] + affine[1, 1])
    c, s = math.cos(angle), math.sin(angle)
    rest = np.array([[c, s], [-s, c]]) @ affine        # what the rotation leaves: symmetric

    spec = spatial.sample_augmentations(1)[0]
    spec.update(do_z_rot=True, z_angle_deg=math.degrees(angle),
                zoom_xyz=(rest[0, 0], rest[1, 1], 1.0),
                shear_xy=(rest[0, 1] / rest[1, 1], rest[1, 0] / rest[0, 0]))
    image = torch.view_as_complex(im.permute(2, 3, 1, 0).contiguous())[None]
    image = spatial.apply(image, aug_spec_list=[spec])[0][0].to(image.dtype)
    return torch.view_as_real(image).permute(3, 2, 0, 1)


def transform(image, t, spatial=None):
    """
    A slice's coil images (coils, H, W) under the transform *t*, in MRAugment's steps: flips,
    quarter turns and the shift on whole pixels, then the affine on the image mirrored beyond
    its edges, read by bilinear interpolation as MRAugment does or, given Augmentrum's module
    *spatial*, by its sinc interpolation.
    """
    im = torch.view_as_real(image).permute(3, 0, 1, 2)
    h, w = im.shape[-2:]
    if t['fliph']:
        im = TF.hflip(im)
    if t['flipv']:
        im = TF.vflip(im)
    if t['quarters']:
        im = torch.rot90(im, t['quarters'], dims=[-2, -1])
    t_x, t_y = int(t['shift'][0] * h), int(t['shift'][1] * w)
    if t_x or t_y:
        pad = [max(t_y, 0), max(-t_x, 0), max(-t_y, 0), max(t_x, 0)]    # left, top, right, bottom
        im = TF.crop(TF.pad(im, padding=pad, padding_mode='reflect'),
                     max(t_x, 0), max(-t_y, 0), h, w)
    angle, shear, scale = t['angle'], t['shear'], t['scale']
    if angle or any(shear) or scale != 1.0:
        im = TF.pad(im, padding=affine_padding(h, w, angle, scale, shear), padding_mode='reflect')
        if spatial is None:
            im = TF.affine(im, angle=angle, scale=scale, shear=shear, translate=[0, 0],
                           interpolation=TF.InterpolationMode.BILINEAR)
        else:
            im = sinc_affine(spatial, im, t)
        im = TF.center_crop(im, (h, w))
    return torch.view_as_complex(im.permute(1, 2, 3, 0).contiguous())


def augmenter(condition, max_steps, rng):
    """
    The condition's transform of a step's coil images (n, coils, H, W), (images, step):
    mraugment and mraugment-sinc draw as MRAugment does, its strength rising over the training,
    and differ in how the affine reads the image; only-<kind> is mraugment-sinc with one kind of
    transform; augmentrum and its wider variants are the module's own recipe.
    """
    if condition == 'none':
        return lambda images, step: images
    if condition in RECIPES:
        spatial = SpatialAugmentations(**RECIPES[condition])
        return lambda images, step: spatial.apply(
            images.permute(0, 2, 3, 1),
            aug_spec_list=spatial.sample_augmentations(len(images), rng=rng),
        )[0].permute(0, 3, 1, 2).to(images.dtype)
    c = MRAUGMENT['decay']
    strength = lambda step: (MRAUGMENT['strength'] * (1 - math.exp(-c * step / max_steps))
                             / (1 - math.exp(-c)))
    spatial = None if condition == 'mraugment' else SpatialAugmentations(**SINC)
    return lambda images, step: torch.stack([
        transform(im, draw(strength(step), rng, ONLY.get(condition)), spatial) for im in images])


#************#
#   models   #
#************#
def block(c_in, c_out):
    """fastMRI's block: two convolutions, each instance-normed and activated."""
    layers = []
    for c in (c_in, c_out):
        layers += [nn.Conv2d(c, c_out, 3, padding=1, bias=False), nn.InstanceNorm2d(c_out),
                   nn.LeakyReLU(0.2, inplace=True)]
    return nn.Sequential(*layers)


#**************************************************************************************************#
#                                            Class UNet                                            #
#**************************************************************************************************#
#                                                                                                  #
# fastMRI's U-Net: average-pooled encoder, transposed-convolution decoder, skips by concatenation. #
#                                                                                                  #
#**************************************************************************************************#
class UNet(nn.Module):
    """
    fastMRI's U-Net: average-pooled encoder, transposed-convolution decoder, skips by
    concatenation.

    *chans* channels at the first level, doubled at each of its "POOLS" poolings.
    """

    def __init__(self, c_in, c_out, chans):
        super().__init__()
        widths = [chans * 2 ** i for i in range(POOLS + 1)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([c_in] + widths, widths))
        self.up = nn.ModuleList(
            nn.Sequential(nn.ConvTranspose2d(c, c // 2, 2, stride=2, bias=False),
                          nn.InstanceNorm2d(c // 2), nn.LeakyReLU(0.2, inplace=True))
            for c in widths[:0:-1])
        self.merge = nn.ModuleList(block(c, c // 2) for c in widths[:0:-1])
        self.out = nn.Conv2d(chans, c_out, 1)

    def forward(self, x):
        skips = []
        for down in self.down[:-1]:
            skips.append(down(x))
            x = F.avg_pool2d(skips[-1], 2)
        x = self.down[-1](x)
        for up, merge in zip(self.up, self.merge):
            x = merge(torch.cat((up(x), skips.pop()), dim=1))
        return self.out(x)

    def complex(self, x):
        """Complex images (n, H, W) through the network as real and imaginary channels, each
        standardised per image (fastMRI's NormUnet)."""
        v = torch.view_as_real(x).permute(0, 3, 1, 2)
        mean, std = v.mean((2, 3), keepdim=True), v.std((2, 3), keepdim=True)
        v = self((v - mean) / std) * std + mean
        return torch.view_as_complex(v.permute(0, 2, 3, 1).contiguous())


#**************************************************************************************************#
#                                           Class VarNet                                           #
#**************************************************************************************************#
#                                                                                                  #
# The end-to-end variational network: cascades of a data-consistency step and a U-Net in k-space.  #
#                                                                                                  #
#**************************************************************************************************#
class VarNet(nn.Module):
    """
    The end-to-end variational network: cascades of a data-consistency step and a U-Net in
    k-space.

    Each cascade takes k <- k - w mask (k - k0) - E(R(E^H(k))): k0 the measured lines, w a
    learned step, R its U-Net on the coil-combined image and E the coils' sensitivities, which a
    further U-Net estimates from the centre's lines.
    """

    def __init__(self):
        super().__init__()
        self.sens = UNet(2, 2, SENS_CHANS)
        self.cascades = nn.ModuleList(UNet(2, 2, CHANS) for _ in range(CASCADES))
        self.steps = nn.Parameter(torch.ones(CASCADES))

    def forward(self, k0, mask, centre):
        low = ifft2c(k0 * centre)
        sens = self.sens.complex(low.flatten(0, 1)).unflatten(0, low.shape[:2])
        sens = sens / rss(sens)[:, None]
        k = k0
        for cascade, step in zip(self.cascades, self.steps):
            image = (ifft2c(k) * sens.conj()).sum(1)
            k = k - step * mask * (k - k0) - fft2c(cascade.complex(image)[:, None] * sens)
        return rss(ifft2c(k))


#**************************************************************************************************#
#                                         Class ImageUNet                                          #
#**************************************************************************************************#
#                                                                                                  #
# fastMRI's baseline: a U-Net from the zero-filled sum-of-squares image, standardised, to the      #
# image.                                                                                           #
#                                                                                                  #
#**************************************************************************************************#
class ImageUNet(nn.Module):
    """
    fastMRI's baseline: a U-Net from the zero-filled sum-of-squares image, standardised, to the
    image.
    """

    def __init__(self):
        super().__init__()
        self.unet = UNet(1, 1, UNET_CHANS)

    def forward(self, k0, mask, centre):
        x = rss(ifft2c(k0))[:, None]
        mean, std = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True)
        return (self.unet((x - mean) / std) * std + mean)[:, 0]


def build(model):
    return VarNet() if model == 'varnet' else ImageUNet()


#*************#
#   scoring   #
#*************#
def ssim(x, y, window=7, k1=0.01, k2=0.03):
    """fastMRI's structural similarity of images (n, H, W) on a data range of one, per image."""
    x, y = x[:, None], y[:, None]
    w = torch.ones(1, 1, window, window, device=x.device) / window ** 2
    unbiased = window ** 2 / (window ** 2 - 1)
    ux, uy = F.conv2d(x, w), F.conv2d(y, w)
    vx = unbiased * (F.conv2d(x * x, w) - ux * ux)
    vy = unbiased * (F.conv2d(y * y, w) - uy * uy)
    vxy = unbiased * (F.conv2d(x * y, w) - ux * uy)
    s = ((2 * ux * uy + k1 ** 2) * (2 * vxy + k2 ** 2)
         / ((ux ** 2 + uy ** 2 + k1 ** 2) * (vx + vy + k2 ** 2)))
    return s.mean((1, 2, 3))


def metrics(images, target):
    """fastMRI's scores of a scan's images (slices, H, W) against its fully sampled ones."""
    return dict(ssim=float(ssim(images, target).mean()),
                psnr=float(10 * torch.log10(target.max() ** 2 / F.mse_loss(images, target))),
                nmse=float((images - target).pow(2).sum() / target.pow(2).sum()))


@torch.no_grad()
def reconstruct(net, scan, acceleration, device):
    """
    A scan (name, k-space, acquired lines) under masks fixed by its name: the network's images,
    the zero-filled input's and the fully sampled ones, each (slices, H, W).
    """
    name, k, lines = scan
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    k0, mask, centre, target = measure(ifft2c(k.to(device)), [lines] * len(k), acceleration, rng)
    return net(k0, mask, centre), rss(ifft2c(k0)), target


def named(path):
    return (os.path.basename(path)[:-3], *load_scan(path))


#**************#
#   training   #
#**************#
def run_id(cfg):
    return (f"{cfg['model']}__{cfg['condition']}__acc{cfg['acceleration']}"
            f"__n{cfg['n_subjects']}__s{cfg['seed']}")


def train(cfg):
    """
    One run (model, condition, acceleration, n_subjects, seed): trains for max_steps on slices of
    the seed's first n_subjects training subjects, new masks every step, scores the validation
    scans every eval_every steps and keeps the weights of the best SSIM. A finished run is
    skipped.
    """
    rid = run_id(cfg)
    run_dir = os.path.join(cfg['out'], 'runs', rid)
    result_path = os.path.join(run_dir, 'result.json')
    if os.path.isfile(result_path):
        print(f'[skip] {rid} is finished', flush=True)
        return
    os.makedirs(run_dir, exist_ok=True)
    t_start, t_val = time.time(), 0.0
    device = torch.device(cfg['device'])
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])

    files = scans('train', cfg['data_dir'])
    subjects = [str(s) for s in rng.permutation(sorted(files))[:cfg['n_subjects']]]
    loader = torch.utils.data.DataLoader(
        Scans([p for s in subjects for p in files[s]], cfg['seed']), batch_size=None,
        num_workers=cfg['workers'])
    val_files = scans('val', cfg['data_dir'])
    val = [named(p) for s in sorted(val_files)[:VAL_SUBJECTS] for p in val_files[s]]

    net = build(cfg['model']).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=MODELS[cfg['model']])
    augment = augmenter(cfg['condition'], cfg['max_steps'], rng)

    history, running, best = [], [], dict(val_ssim=-1.0)
    for step, (k, lines) in enumerate(slices(loader, cfg['batch'], rng), 1):
        images = augment(ifft2c(k.to(device)), step)
        k0, mask, centre, target = measure(images, lines, cfg['acceleration'], rng)
        output = net(k0, mask, centre)
        loss = (F.l1_loss(output, target) if cfg['model'] == 'unet'
                else 1 - ssim(output, target).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.detach())
        if step % cfg['eval_every'] and step != cfg['max_steps']:
            continue
        t0 = time.time()
        scores = [metrics(*reconstruct(net, scan, cfg['acceleration'], device)[::2])
                  for scan in val]
        t_val += time.time() - t0
        row = dict(step=step, train_loss=float(torch.stack(running).mean()),
                   **{f'val_{m}': float(np.mean([s[m] for s in scores])) for m in scores[0]})
        if not np.isfinite(row['train_loss']):
            raise FloatingPointError(f'non-finite training loss at step {step}')
        history.append(row)
        running = []
        if row['val_ssim'] > best['val_ssim']:
            best = row
            svs.atomic_save(net.state_dict(), os.path.join(run_dir, 'best.pt'))
        svs.write_curve(history, os.path.join(run_dir, 'curve.csv'))
        print(f"{rid} step {step:7d}  train {row['train_loss']:.4f}  val SSIM "
              f"{row['val_ssim']:.4f}  PSNR {row['val_psnr']:.2f}  NMSE {row['val_nmse']:.4f}  "
              f"({(time.time() - t_start - t_val) / step * 1e3:.0f} ms/step, validation "
              f"{t_val / len(history):.0f} s)", flush=True)
        if step == cfg['max_steps']:
            break

    svs.write_json(dict(run_id=rid, config=cfg, train_subjects=subjects,
                        val_scans=[name for name, *_ in val], history=history, best=best,
                        total_s=time.time() - t_start,
                        finished=time.strftime('%Y-%m-%d %H:%M:%S')), result_path)


def grid(args):
    """Every run, one after another, the slower network first."""
    for model in MODELS:
        for acceleration in CENTRE:
            for n in N_SUBJECTS:
                for condition in CONDITIONS:
                    train(dict(vars(args), model=model, acceleration=acceleration, n_subjects=n,
                               condition=condition))


#**********#
#   test   #
#**********#
def test(args):
    """
    Every finished run's best weights on the test subjects' scans: runs/<run>/test.csv, a row per
    scan with the network's scores and the zero-filled input's.
    """
    device = torch.device(args.device)
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.out, 'runs', '*', 'result.json'))):
        with open(path) as f:
            cfg = json.load(f)['config']
        net = build(cfg['model']).to(device)
        net.load_state_dict(torch.load(os.path.join(os.path.dirname(path), 'best.pt'),
                                       map_location=device))
        runs[os.path.dirname(path)] = (net, cfg['acceleration'], [])
    for paths in scans('test', args.data_dir).values():
        for scan in map(named, paths):
            for net, acceleration, rows in runs.values():
                output, zero_filled, target = reconstruct(net, scan, acceleration, device)
                rows.append(dict(scan=scan[0], **metrics(output, target),
                                 **{f'input_{m}': v
                                    for m, v in metrics(zero_filled, target).items()}))
    for run_dir, (_, _, rows) in runs.items():
        svs.write_curve(rows, os.path.join(run_dir, 'test.csv'))
        print(f"{os.path.basename(run_dir)}  SSIM {np.mean([r['ssim'] for r in rows]):.4f}  "
              f"(input {np.mean([r['input_ssim'] for r in rows]):.4f})", flush=True)


#*************#
#   figures   #
#*************#
FIGURES = 'results/m4raw/figures'
#: the conditions as the figures draw them: (condition, label, colour, marker)
NETS = (('none', 'No augmentation', svf.NONE_COLOR, 'o'),
        ('mraugment', 'MRAugment', '#EE7733', 's'),
        ('mraugment-sinc', 'MRAugment, sinc', svf.BEST_SINGLE_COLOR, 'D'),
        ('augmentrum', 'Augmentrum', svf.AUGMENTRUM, '^'))
NAMES = {'varnet': 'Unrolled network', 'unet': 'U-Net'}
CONTRASTS = (('T101', 'T1w'), ('T201', 'T2w'), ('FLAIR01', 'FLAIR'))
SCORES = ('ssim', 'psnr', 'nmse')
AUGMENTED = NETS[1:]
CELLS = [(model, acceleration) for model in MODELS for acceleration in CENTRE]
#: the second ablation's conditions beside the grid's: (condition, label, colour)
RANGES = (NETS[1][:3], NETS[3][:3],
          ('augmentrum-x2', 'Augmentrum, ranges ×2', svf.AUGMENTRUM),
          ('augmentrum-x4', 'Augmentrum, ranges ×4', svf.AUGMENTRUM),
          ('augmentrum-wide', "Augmentrum, MRAugment's ranges", svf.AUGMENTRUM))
SINGLE = (NETS[1][:3], NETS[2][:3]) + tuple(
    (f'only-{kind}', f'{text} alone', svf.BEST_SINGLE_COLOR) for kind, text in (
        ('flips', 'Flips'), ('quarters', 'Quarter turns'), ('translation', 'Translation'),
        ('rotation', 'Rotation'), ('zoom', 'Scaling'), ('shear', 'Shearing')))
#: no transform, as "draw" writes one
STILL = dict(fliph=False, flipv=False, quarters=0, shift=[0.0, 0.0], angle=0.0, shear=[0.0, 0.0],
             scale=1.0)


def example(data_dir, contrast, split='val', subject=None):
    """The scan of *contrast* of the split's first subject, or of *subject*: (name, k-space,
    acquired lines)."""
    files = scans(split, data_dir)
    return named(next(p for p in files[subject or next(iter(files))] if contrast in p))


def show(ax, image, vmax, vmin=0, cmap='gray'):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def fig_conditions(data_dir, out, seed=3):
    """
    What each condition trains on: a slice per contrast as scanned and under one draw of every
    augmented condition at its full strength. MRAugment and its sinc reading share the draw.
    """
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(CONTRASTS), len(NETS), figsize=(svf.COL2, 0.76 * svf.COL2),
                             gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for row, (contrast, text) in enumerate(CONTRASTS):
        _, k, _ = example(data_dir, contrast)
        images = ifft2c(k[len(k) // 2][None])
        vmax = float(rss(images).quantile(0.999))
        for ax, (condition, label, color, _) in zip(axes[row], NETS):
            augment = augmenter(condition, 1, np.random.default_rng([seed, row]))
            show(ax, rss(augment(images, 1))[0], vmax)
            if row == 0:
                ax.set_title(label, color=color, fontweight='bold', fontsize=7.5, pad=3)
        axes[row, 0].set_ylabel(text)
    svf.save(fig, f'{out}/showcase', 'conditions')
    plt.close(fig)


def fig_interpolation(data_dir, out, angle=7.0, patch=(104, 150, 40), air=24):
    """
    One rotation by *angle* degrees read two ways: a slice as scanned, under MRAugment's bilinear
    reading and under Augmentrum's sinc reading, each with the *patch* (row, column, size)
    enlarged below; under each the noise's standard deviation in the air of the image's four
    corners (*air* pixels wide, real part, every coil) against the scan's.
    """
    plt = svf.paper_style()
    _, k, _ = example(data_dir, CONTRASTS[0][0])
    image = ifft2c(k[len(k) // 2])
    t = dict(STILL, angle=angle)
    panels = (('As scanned', svf.NONE_COLOR, image),
              ('MRAugment: bilinear', NETS[1][2], transform(image, t)),
              ('Augmentrum: sinc', NETS[3][2], transform(image, t, SpatialAugmentations(**SINC))))
    corners = [(slice(None), rows, cols) for rows in (slice(air), slice(-air, None))
               for cols in (slice(air), slice(-air, None))]
    noise = lambda im: float(torch.cat([im.real[c].flatten() for c in corners]).std())
    vmax = float(rss(image[None]).quantile(0.999))
    r, c, size = patch
    fig, axes = plt.subplots(2, len(panels), figsize=(0.78 * svf.COL2, 0.55 * svf.COL2),
                             gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for col, (text, color, im) in enumerate(panels):
        picture = rss(im[None])[0]
        show(axes[0, col], picture, vmax)
        axes[0, col].add_patch(plt.Rectangle((c, r), size, size, fill=False, ec='white', lw=0.7))
        axes[0, col].set_title(text, color=color, fontweight='bold', fontsize=7.5, pad=3)
        show(axes[1, col], picture[r:r + size, c:c + size], vmax)
        axes[1, col].set_xlabel(f'Noise in air: {100 * noise(im) / noise(image):.0f} %',
                                color=color)
    fig.text(0.5, 0.02, f'Rotated by {angle:g}°. Noise in air: the standard deviation in the '
             'four corners, against the scan as acquired', ha='center', va='top', fontsize=6.5,
             color=svf.REF_TEXT)
    svf.save(fig, f'{out}/showcase', 'interpolation')
    plt.close(fig)


def phase(plt, ax, image, floor):
    """A complex image's phase, grey where its magnitude is under *floor*."""
    cmap = plt.get_cmap('twilight').copy()
    cmap.set_bad('#D9D9D9')
    show(ax, np.ma.masked_where(image.abs() < floor, image.angle()), np.pi, -np.pi, cmap)


def fig_transforms(data_dir, out):
    """
    Augmentrum's spatial transforms one at a time on a slice's complex coil images, read by sinc
    interpolation: the sum-of-squares image, the first coil's phase and the k-space's magnitude
    (logarithmic).
    """
    plt = svf.paper_style()
    spatial = SpatialAugmentations(**SINC)
    still = spatial.sample_augmentations(1)[0]
    columns = (('As scanned', {}),
               ('Shift\n10 % and 5 %', dict(do_translate=True, tx=0.2, ty=0.1)),
               ('Rotation\n15°', dict(do_z_rot=True, z_angle_deg=15.0)),
               ('Zoom\n1.25×', dict(do_zoom=True, zoom_xyz=(0.8, 0.8, 1.0))),
               ('Zoom per axis\n1.25× and 0.85×', dict(do_anisotropic=True,
                                                       zoom_xyz=(0.8, 1 / 0.85, 1.0))),
               ('Shear\n0.2', dict(do_shear=True, shear_xy=(0.2, 0.0))),
               ('Flip', dict(do_flip=True, flip_y=True)))
    columns += (('All together', {k: v for _, spec in columns for k, v in spec.items()}),)
    _, k, _ = example(data_dir, CONTRASTS[0][0])
    images = ifft2c(k[len(k) // 2][None])
    vmax = float(rss(images).quantile(0.999))
    spectrum = lambda im: rss(fft2c(im))[0].clamp_min(1e-9).log10()
    k_max = float(spectrum(images).max())
    fig, axes = plt.subplots(3, len(columns), figsize=(svf.COL2, 0.4 * svf.COL2),
                             gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for col, (text, spec) in enumerate(columns):
        im = spatial.apply(images.permute(0, 2, 3, 1), aug_spec_list=[dict(still, **spec)]
                           )[0].permute(0, 3, 1, 2).to(images.dtype) if spec else images
        show(axes[0, col], rss(im)[0], vmax)
        phase(plt, axes[1, col], im[0, 0], 0.08 * vmax)
        show(axes[2, col], spectrum(im), k_max, k_max - 3.5, 'magma')
        axes[0, col].set_title(text, fontsize=6.5, pad=3)
    for ax, text in zip(axes[:, 0], ('Image', 'Phase, coil 1', 'k-space')):
        ax.set_ylabel(text)
    svf.save(fig, f'{out}/showcase', 'transforms')
    plt.close(fig)


def fig_example(data_dir, out, seed=5):
    """
    A training example from scan to network: a slice's coil images as scanned, after one draw of
    Augmentrum's recipe (magnitude and phase), their k-space with the lines kept at each
    acceleration, and the fully sampled target beside the zero-filled inputs.
    """
    plt = svf.paper_style()
    rng = np.random.default_rng(seed)
    _, k, lines = example(data_dir, CONTRASTS[1][0])
    images = ifft2c(k[len(k) // 2][None])
    augmented = augmenter('augmentrum', 1, rng)(images, 1)
    vmax = float(images.abs().quantile(0.9995))
    coils = images.shape[1]
    fig = plt.figure(figsize=(0.8 * svf.COL2, 1.08 * svf.COL2))
    top = fig.add_gridspec(3, coils, left=0.06, right=1, top=0.96, bottom=0.45, wspace=0.03,
                           hspace=0.03)
    for row, text in enumerate(('As scanned', 'Augmented', 'Augmented, phase')):
        for coil in range(coils):
            ax = fig.add_subplot(top[row, coil])
            if row == 2:
                phase(plt, ax, augmented[0, coil], 0.1 * vmax)
            else:
                show(ax, (images, augmented)[row][0, coil].abs(), vmax)
            if row == 0:
                ax.set_title(f'Coil {coil + 1}', fontsize=7, pad=3)
            if coil == 0:
                ax.set_ylabel(text)
    low = fig.add_gridspec(2, 3, left=0.185, right=0.875, top=0.41, bottom=0.02, wspace=0.03,
                           hspace=0.03)
    k0 = {1: fft2c(augmented)}
    for acceleration in CENTRE:
        k0[acceleration] = measure(augmented, [lines], acceleration, rng)[0]
    spectrum = lambda x: rss(x)[0].clamp_min(1e-9).log10()
    k_max = float(spectrum(k0[1]).max())
    for col, (acceleration, x) in enumerate(k0.items()):
        ax = fig.add_subplot(low[0, col])
        show(ax, spectrum(x), k_max, k_max - 3.5, 'magma')
        ax.set_title('Fully sampled' if acceleration == 1 else
                     f'{acceleration}×: {int(x[0, 0].abs().sum(0).count_nonzero())} of '
                     f'{lines[1] - lines[0]} lines', fontsize=7, pad=3)
        if col == 0:
            ax.set_ylabel('k-space')
        ax = fig.add_subplot(low[1, col])
        show(ax, rss(ifft2c(x))[0], float(rss(augmented).quantile(0.999)))
        ax.set_xlabel('Target' if acceleration == 1 else 'Zero-filled input')
        if col == 0:
            ax.set_ylabel('Sum of squares')
    svf.save(fig, f'{out}/showcase', 'training_example')
    plt.close(fig)


def fig_noise(data_dir, out, at=7.0, air=24, slices=6, size=128):
    """
    What reading a rotated image does to its noise, for MRAugment's bilinear reading and
    Augmentrum's sinc reading: the standard deviation an image of white noise keeps against the
    rotation angle (the middle half of *size* pixels), and the power over spatial frequency of a
    scan's noise after a rotation by *at* degrees (real part, every coil, the air in the four
    corners of its middle *slices*).
    """
    plt = svf.paper_style()
    readings = (('MRAugment: bilinear', NETS[1][2], 's', None),
                ('Augmentrum: sinc', NETS[3][2], '^', SpatialAugmentations(**SINC)))
    turn = lambda image, angle, reader: transform(image, dict(STILL, angle=angle), reader)
    fig, (left, right) = plt.subplots(1, 2, figsize=(svf.COL2, 2.5), gridspec_kw=dict(wspace=0.3))

    noise = torch.randn(4, size, size, dtype=torch.complex64, generator=torch.manual_seed(0))
    middle = (..., slice(size // 4, -size // 4), slice(size // 4, -size // 4))
    angles = (1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 75, 85, 88, 90)
    left.axhline(100, color=svf.NONE_COLOR, lw=1.2)
    for text, color, marker, reader in readings:
        kept = [100 * float(turn(noise, angle, reader)[middle].std() / noise[middle].std())
                for angle in angles]
        left.plot(angles, kept, '-', marker=marker, color=color, ms=3.4, mec='white', mew=0.4)
    left.set_ylim(0, 115)
    left.set_xticks(range(0, 91, 15))
    left.set_xlabel('Rotation [°]')
    left.set_ylabel('Noise kept [%]')
    left.set_title('White noise', loc='left', fontsize=7.5)

    _, k, _ = example(data_dir, CONTRASTS[0][0])
    images = ifft2c(k[(len(k) - slices) // 2:][:slices])
    corners = [(..., rows, cols) for rows in (slice(air), slice(-air, None))
               for cols in (slice(air), slice(-air, None))]
    patches = lambda ims: torch.stack([im.real[c] for im in ims for c in corners]).flatten(0, 1)
    f = torch.fft.fftfreq(air)
    radius = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2).flatten()
    bins = torch.linspace(0, 0.5, 9)

    def power(p):
        spectrum = torch.fft.fft2(p - p.mean((-2, -1), keepdim=True)).abs().pow(2).mean(0)
        return np.array([float(spectrum.flatten()[(radius >= lo) & (radius < hi)].mean())
                         for lo, hi in zip(bins[:-1], bins[1:])])

    scan = power(patches(images))
    lines = [('As scanned', svf.NONE_COLOR, 'o', scan)] + [
        (text, color, marker, power(patches([turn(im, at, reader) for im in images])))
        for text, color, marker, reader in readings]
    for text, color, marker, spectrum in lines:
        right.plot((bins[:-1] + bins[1:]) / 2, spectrum / scan.mean(), '-', marker=marker,
                   color=color, ms=3.4, mec='white', mew=0.4, label=text)
    right.set_ylim(0, None)
    right.set_xlabel('Spatial frequency [cycles per pixel]')
    right.set_ylabel("Noise power [the scan's mean = 1]")
    right.set_title(f'A scan\'s noise in air after {at:g}°', loc='left', fontsize=7.5)
    right.legend(loc='lower left', handletextpad=0.5)
    for ax in (left, right):
        svf.grid(ax, 'y')
    svf.save(fig, f'{out}/showcase', 'interpolation_noise')
    plt.close(fig)


def per_subject(rows):
    """Scans' scores (subject, scan, values) as {score: its mean per subject, by subject}."""
    scores = {}
    for subject, _, values in rows:
        scores.setdefault(subject, []).append(values)
    return dict(zip(SCORES, np.array([np.mean(v, 0) for _, v in sorted(scores.items())])
                    .reshape(-1, len(SCORES)).T))


def grid_runs(out):
    """
    The grid's runs {(model, condition, acceleration, subjects): {seed: the run's history and,
    where 'test' has scored it, its scores on the test subjects, a mean per subject, over all
    their scans and, under 'contrasts', over each contrast's}}.
    """
    runs = {}
    for path in glob.glob(os.path.join(out, 'runs', '*', 'result.json')):
        with open(path) as f:
            result = json.load(f)
        c, rows = result['config'], []
        test_path = os.path.join(os.path.dirname(path), 'test.csv')
        if os.path.isfile(test_path):
            with open(test_path) as f:
                rows = [(*row['scan'].split('_'), [float(row[m]) for m in SCORES])
                        for row in csv.DictReader(f)]
        cell = runs.setdefault((c['model'], c['condition'], c['acceleration'], c['n_subjects']), {})
        cell[c['seed']] = dict(
            history=result['history'], **per_subject(rows),
            contrasts={text: per_subject([r for r in rows if r[1].startswith(key[:-2])])
                       for key, text in CONTRASTS})
    return runs


def test_ssim(runs, model, condition, acceleration, n):
    """A cell's scored runs {seed: the SSIM per test subject}."""
    cell = runs.get((model, condition, acceleration, n), {})
    return {seed: run['ssim'] for seed, run in sorted(cell.items()) if len(run['ssim'])}


def gains(runs, model, condition, acceleration, n, against='none'):
    """What *condition* changes in a cell's test SSIM against the condition *against* trained on
    the same seed (the same subjects), subject by subject: {seed: the change per test subject}."""
    ours, theirs = (test_ssim(runs, model, c, acceleration, n) for c in (condition, against))
    return {seed: ours[seed] - theirs[seed] for seed in ours if seed in theirs}


def grid_table(runs, out):
    """Every scored run (CSV): its test scores as the mean over the test subjects, the SSIM with
    its standard error and its change against no augmentation, subject by subject."""
    rows = []
    for (model, condition, acceleration, n), cell in sorted(runs.items()):
        gain = gains(runs, model, condition, acceleration, n)
        for seed, run in sorted(cell.items()):
            if len(run['ssim']):
                row = dict(model=model, condition=condition, acceleration=acceleration,
                           subjects=n, seed=seed, test_subjects=len(run['ssim']),
                           **{m: run[m].mean() for m in SCORES})
                row['ssim_se'] = svf.mean_se(run['ssim'])[1]
                row['ssim_gain'], row['ssim_gain_se'] = (
                    svf.mean_se(gain[seed]) if seed in gain else (np.nan, np.nan))
                rows.append(row)
    if rows:
        svs.write_curve(rows, os.path.join(out, 'ablation', 'scores.csv'))


def panels(plt, height):
    """The figure and its panels (axes, model, acceleration), a row per network and a column per
    acceleration, each over the training subjects."""
    fig, axes = plt.subplots(len(MODELS), len(CENTRE), figsize=(svf.COL2, height), sharex=True,
                             gridspec_kw=dict(wspace=0.25, hspace=0.2), squeeze=False)
    drawn = [(axes[row, col], model, acceleration) for row, model in enumerate(MODELS)
             for col, acceleration in enumerate(CENTRE)]
    for ax, model, acceleration in drawn:
        ax.set_xscale('log')
        ax.set_xticks(N_SUBJECTS, [str(n) for n in N_SUBJECTS])
        ax.minorticks_off()
        ax.set_title(f'{NAMES[model]}, {acceleration}×', loc='left', fontsize=7.5)
        svf.grid(ax, 'y')
    fig.supxlabel('Training subjects', y=0.02, fontsize=7.5)
    fig.text(0.9, 0.0, 'Filled: mean over the training seeds; open: each seed', ha='right',
             va='top', color=svf.REF_TEXT)
    return fig, drawn


def fig_subjects(runs, out):
    """The test SSIM of every condition against the training subjects: the mean over the
    training seeds, each seed open beside it."""
    plt = svf.paper_style()
    fig, drawn = panels(plt, 4.2)
    for ax, model, acceleration in drawn:
        for condition, text, color, marker in NETS:
            scores = {n: [s.mean() for s in test_ssim(runs, model, condition, acceleration,
                                                      n).values()] for n in N_SUBJECTS}
            scores = {n: s for n, s in scores.items() if s}
            ax.plot(list(scores), [np.mean(s) for s in scores.values()], '-', marker=marker,
                    color=color, ms=3.4, lw=1.2, mec='white', mew=0.4, label=text)
            for n, s in scores.items():
                if len(s) > 1:
                    ax.plot([n] * len(s), s, ls='none', marker=marker, ms=2.4, mfc='white',
                            mec=color, mew=0.6, zorder=1)
        ax.set_ylabel('Test SSIM')
    drawn[0][0].legend(loc='lower left', ncol=len(NETS), bbox_to_anchor=(0.0, 1.12),
                       handletextpad=0.4, columnspacing=1.2)
    svf.save(fig, f'{out}/ablation', 'subjects')
    plt.close(fig)


def strips(runs, conditions, against, ylabel, name, out):
    """
    What *conditions* change in the test SSIM against the condition *against* trained on the same
    subjects: every test subject (the mean over the training seeds) and, as a bar with its value,
    their mean; a row per network and acceleration, a column per number of training subjects.
    """
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(CELLS), len(N_SUBJECTS), figsize=(svf.COL2, 6.0), sharex=True,
                             gridspec_kw=dict(wspace=0.36, hspace=0.14))
    rng = np.random.default_rng(0)
    for row, (model, acceleration) in enumerate(CELLS):
        for col, n in enumerate(N_SUBJECTS):
            ax = axes[row, col]
            ax.axhline(0, color=svf.NONE_COLOR, lw=0.9, zorder=1)
            for x, (condition, text, color, _) in enumerate(conditions):
                gain = np.mean(list(gains(runs, model, condition, acceleration, n,
                                          against).values()), 0)
                ax.plot(x + rng.uniform(-0.17, 0.17, len(gain)), gain, 'o', ms=2.2, color=color,
                        alpha=0.4, mew=0, zorder=2)
                ax.plot([x - 0.3, x + 0.3], [gain.mean()] * 2, color=color, lw=1.6, zorder=3,
                        label=text)
                under = gain.max() < 0
                ax.annotate(f'{gain.mean():+.3f}', (x, gain.min() if under else gain.max()),
                            xytext=(0, -2.5 if under else 2.5), textcoords='offset points',
                            ha='center', va='top' if under else 'bottom', color=color,
                            fontsize=6.5)
            ax.margins(x=0.18, y=0.16)
            ax.set_xticks([])
            if row == 0:
                ax.set_title(svf.subjects(n))
            svf.grid(ax, 'y')
        axes[row, 0].set_ylabel(f'{NAMES[model]}, {acceleration}×')
    axes[0, 0].legend(loc='lower left', ncol=len(conditions), bbox_to_anchor=(0.0, 1.2),
                      handlelength=1.2, handletextpad=0.5, columnspacing=1.4)
    fig.supylabel(ylabel, x=0.02, fontsize=7.5)
    fig.text(0.9, 0.09, 'Dots: the 25 test subjects; bar and number: their mean', ha='right',
             va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/ablation', name)
    plt.close(fig)


def fig_gain(runs, out):
    strips(runs, AUGMENTED, 'none', 'Test SSIM against no augmentation (↑ better)', 'gain', out)


def fig_versus(runs, out):
    strips(runs, AUGMENTED[1:], 'mraugment', 'Test SSIM against MRAugment (↑ better)',
           'against_mraugment', out)


def fig_rows(runs, conditions, sizes, name, out, acceleration=8):
    """
    What each of *conditions* changes in the test SSIM against no augmentation trained on the
    same subjects (the first training seed): every test subject and, as a bar with its value,
    their mean; a row per network, a column per number of training subjects. Drawn once every
    condition is scored.
    """
    gain = {(model, n, c): gains(runs, model, c, acceleration, n).get(0)
            for model in MODELS for n in sizes for c, _, _ in conditions}
    if any(g is None for g in gain.values()):
        return
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(MODELS), len(sizes), sharex='col', sharey=True,
                             figsize=(svf.COL2, 0.4 * len(conditions) + 1.0),
                             gridspec_kw=dict(wspace=0.12, hspace=0.12))
    rng = np.random.default_rng(0)
    for row, model in enumerate(MODELS):
        for col, n in enumerate(sizes):
            ax = axes[row, col]
            ax.axvline(0, color=svf.NONE_COLOR, lw=0.9, zorder=1)
            for y, (condition, _, color) in enumerate(conditions):
                g = gain[model, n, condition]
                ax.plot(g, y + rng.uniform(-0.2, 0.2, len(g)), 'o', ms=2.2, color=color,
                        alpha=0.4, mew=0, zorder=2)
                ax.plot([g.mean()] * 2, [y - 0.34, y + 0.34], color=color, lw=1.6, zorder=3)
                ax.annotate(f'{g.mean():+.3f}', (g.max(), y), xytext=(3, 0),
                            textcoords='offset points', va='center', color=color, fontsize=6.5)
            ax.locator_params(axis='x', nbins=4)
            if row == 0:
                ax.set_title(svf.subjects(n))
            svf.grid(ax, 'x')
        axes[row, 0].set_yticks(range(len(conditions)), [text for _, text, _ in conditions])
        for tick, (_, _, color) in zip(axes[row, 0].get_yticklabels(), conditions):
            tick.set_color(color)
        axes[row, 0].set_ylabel(NAMES[model])
    axes[0, 0].invert_yaxis()
    for ax in axes[0]:
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))
    fig.supxlabel('Test SSIM against no augmentation (→ better)', y=0.0, fontsize=7.5)
    fig.text(0.9, -0.06, f'Dots: the 25 test subjects; bar and number: their mean. '
             f'{acceleration}×, one training seed', ha='right', va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/ablation', name)
    plt.close(fig)


def fig_scores(runs, out):
    """The test SSIM of every cell as a table, the mean over the training seeds: shaded by how
    far it lies under the best condition at that number of training subjects, the best in bold."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(svf.COL2, 2.7), gridspec_kw=dict(wspace=0.04,
                                                                           hspace=0.22))
    for ax, (model, acceleration) in zip(axes.ravel(), CELLS):
        table = np.array([[np.mean([s.mean() for s in test_ssim(runs, model, condition,
                                                                acceleration, n).values()])
                           for n in N_SUBJECTS] for condition, *_ in NETS])
        ax.imshow(table.max(0) - table, cmap='Greys', vmin=0, vmax=0.06, aspect='auto')
        for (row, col), value in np.ndenumerate(table):
            best = value == table[:, col].max()
            ax.text(col, row, f'{value:.3f}', ha='center', va='center', fontsize=7.5,
                    fontweight='bold' if best else 'normal',
                    color='white' if table[:, col].max() - value > 0.035 else svf.INK)
        ax.set_xticks(range(len(N_SUBJECTS)), [svf.subjects(n) for n in N_SUBJECTS])
        ax.set_yticks(range(len(NETS)), [text for _, text, _, _ in NETS])
        for tick, (_, _, color, _) in zip(ax.get_yticklabels(), NETS):
            tick.set_color(color)
        ax.tick_params(length=0, labelleft=ax in axes[:, 0], labelbottom=ax in axes[-1])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f'{NAMES[model]}, {acceleration}×', loc='left', fontsize=7.5)
    svf.save(fig, f'{out}/ablation', 'scores')
    plt.close(fig)


def fig_contrasts(runs, model, acceleration, out):
    """
    One network's test scores by contrast: what each augmentation changes against no
    augmentation trained on the same subjects in the SSIM, the PSNR and the NMSE of the T1w, T2w
    and FLAIR scans (the mean over test subjects and training seeds), a column per number of
    training subjects.
    """
    plt = svf.paper_style()
    changes = (('ssim', 'SSIM (↑ better)', lambda ours, none: ours - none),
               ('psnr', 'PSNR [dB] (↑ better)', lambda ours, none: ours - none),
               ('nmse', 'NMSE [%] (↓ better)', lambda ours, none: 100 * (ours / none - 1)))
    fig, axes = plt.subplots(len(changes), len(N_SUBJECTS), figsize=(svf.COL2, 4.6), sharex=True,
                             gridspec_kw=dict(wspace=0.36, hspace=0.14))
    for row, (score, text, change) in enumerate(changes):
        for col, n in enumerate(N_SUBJECTS):
            ax = axes[row, col]
            ax.axhline(0, color=svf.NONE_COLOR, lw=0.9, zorder=1)
            none = runs[model, 'none', acceleration, n]
            for (condition, label, color, marker), dx in zip(AUGMENTED, (-0.22, 0.0, 0.22)):
                cell = runs[model, condition, acceleration, n]
                values = [np.mean([change(cell[seed]['contrasts'][c][score],
                                          none[seed]['contrasts'][c][score]).mean()
                                   for seed in cell]) for _, c in CONTRASTS]
                ax.plot(np.arange(len(CONTRASTS)) + dx, values, ls='none', marker=marker,
                        color=color, ms=4.5, mec='white', mew=0.4, zorder=3, label=label)
            ax.margins(x=0.2, y=0.14)
            ax.set_xticks(range(len(CONTRASTS)), [c for _, c in CONTRASTS])
            if row == 0:
                ax.set_title(svf.subjects(n))
            svf.grid(ax, 'y')
        axes[row, 0].set_ylabel(text)
    axes[0, 0].legend(loc='lower left', ncol=len(AUGMENTED), bbox_to_anchor=(0.0, 1.2),
                      handletextpad=0.2, columnspacing=1.2)
    fig.supylabel(f'{NAMES[model]}, {acceleration}×: change against no augmentation', x=0.01,
                  fontsize=7.5)
    svf.save(fig, f'{out}/ablation', f'contrasts_{model}_acc{acceleration}')
    plt.close(fig)


def fig_recipes(data_dir, out, draws=6, seed=1):
    """
    The two recipes side by side, as the settings "MRAUGMENT" and "SPATIAL" hold them: the range
    each transform is drawn from, the probability of a transform per slice over the training,
    and *draws* draws of each on one slice (MRAugment at its full strength).
    """
    plt = svf.paper_style()
    mra, (_, _, orange, _), (_, _, teal, _) = MRAUGMENT, NETS[1], NETS[3]
    shear = math.degrees(math.atan(SPATIAL['shear_max']))
    zoom = max(1 - SPATIAL['zoom_min'], SPATIAL['zoom_max'] - 1)
    zoom_text = f"{SPATIAL['zoom_min']:g} to {SPATIAL['zoom_max']:g}"
    rows = (('Rotation', 1, f"±{mra['rotation']:g}°",
             SPATIAL['max_z_angle_deg'] / mra['rotation'], f"±{SPATIAL['max_z_angle_deg']:g}°"),
            ('Shift [% of the image]', 1,
             ' and '.join(f'±{100 * t:g}' for t in mra['translation']),
             SPATIAL['translation_frac'] / 2 / max(mra['translation']),
             f"±{50 * SPATIAL['translation_frac']:g}"),
            ('Zoom', 1, f"{1 - mra['scaling']:g} to {1 + mra['scaling']:g}",
             zoom / mra['scaling'], zoom_text),
            ('Zoom per axis', 0, 'none', zoom / mra['scaling'], zoom_text),
            ('Shear', 1, f"±{max(mra['shearing']):g}°", shear / max(mra['shearing']),
             f'±{shear:.1f}°'),
            ('Flips', 1, 'each axis', 1, 'each axis'),
            ('Quarter turns', 1, 'yes', 1 * SPATIAL['allow_rot90'],
             'yes' if SPATIAL['allow_rot90'] else 'none'),
            ('Beyond the image', None, 'mirrored', None, 'zero'),
            ('Read by', None, 'bilinear interpolation', None, 'sinc interpolation'))
    fig = plt.figure(figsize=(svf.COL2, 5.5))
    top = fig.add_gridspec(1, 2, left=0.17, right=0.83, top=0.95, bottom=0.5, wspace=0.3,
                           width_ratios=(1.25, 1))
    ax = fig.add_subplot(top[0])
    for y, (text, ours, ours_text, theirs, theirs_text) in enumerate(rows):
        for dy, size, label, color in ((-0.2, ours, ours_text, orange),
                                       (0.2, theirs, theirs_text, teal)):
            if size is not None:
                ax.barh(y + dy, 2 * size, left=-size, height=0.3, color=color)
            ax.text(-1.0 if size is None else 1.08, y + dy, label, color=color, va='center',
                    fontsize=6.5)
    ax.set_yticks(range(len(rows)), [text for text, *_ in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.02, 1.75)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title('Range of each transform', loc='left', fontsize=7.5)

    ax = fig.add_subplot(top[1])
    x = np.linspace(0, 1, 101)
    strength = mra['strength'] * (1 - np.exp(-mra['decay'] * x)) / (1 - math.exp(-mra['decay']))
    weights = sorted(set(mra['weights'].values()))
    for weight, ls in zip(weights, (svf.DASH, '-')):
        ax.plot(100 * x, weight * strength, color=orange, ls=ls, lw=1.4)
    ax.plot(100 * x, np.full_like(x, SPATIAL['prob']), color=teal, lw=1.4)
    ax.plot(100 * x, np.full_like(x, SPATIAL['prob'] / 2), color=teal, lw=1.4, ls=svf.DASH)
    svf.side_labels(ax, [(weights[1] * strength[-1], 'MRAugment: shift,\nzoom, shear', orange),
                         (weights[0] * strength[-1], 'MRAugment: rotation,\nflips, quarter turns',
                          orange),
                         (SPATIAL['prob'], 'Augmentrum:\nevery transform', teal),
                         (SPATIAL['prob'] / 2, 'Augmentrum:\na flip, per axis', teal)], 103, 0.085)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel('Training [% of the steps]')
    ax.set_ylabel('Probability per slice')
    ax.set_title('How often', loc='left', fontsize=7.5)
    svf.grid(ax, 'y')

    _, k, _ = example(data_dir, CONTRASTS[0][0])
    images = ifft2c(k[len(k) // 2][None]).expand(draws, -1, -1, -1)
    vmax = float(rss(images[:1]).quantile(0.999))
    low = fig.add_gridspec(2, draws, left=0.03, right=1, top=0.4, bottom=0.01, wspace=0.03,
                           hspace=0.03)
    for row, (condition, text, color, _) in enumerate((NETS[1], NETS[3])):
        drawn = rss(augmenter(condition, 1, np.random.default_rng(seed))(images, 1))
        for col in range(draws):
            ax = fig.add_subplot(low[row, col])
            show(ax, drawn[col], vmax)
            if col == 0:
                ax.set_ylabel(text, color=color, fontweight='bold')
    fig.text(0.03, 0.415, f'{draws} draws of each on one slice', fontsize=7.5, va='bottom')
    svf.save(fig, f'{out}/ablation', 'recipes')
    plt.close(fig)


def fig_training(runs, acceleration, out):
    """The validation SSIM over training at one acceleration: a row per network, a column per
    number of training subjects, a line per training seed."""
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(MODELS), len(N_SUBJECTS), figsize=(svf.COL2, 3.8), sharex=True,
                             sharey='row', gridspec_kw=dict(wspace=0.1, hspace=0.14))
    for row, model in enumerate(MODELS):
        for col, n in enumerate(N_SUBJECTS):
            ax = axes[row, col]
            for condition, text, color, _ in NETS:
                cell = runs.get((model, condition, acceleration, n), {})
                for seed, run in sorted(cell.items()):
                    ax.plot([h['step'] / 1000 for h in run['history']],
                            [h['val_ssim'] for h in run['history']], color=color, lw=1.2,
                            label=text if seed == min(cell) else None)
            if row == 0:
                ax.set_title(svf.subjects(n))
            svf.grid(ax, 'y')
        axes[row, 0].set_ylabel(f'{NAMES[model]}\nvalidation SSIM')
    axes[0, 0].legend(loc='lower left', ncol=len(NETS), bbox_to_anchor=(0.0, 1.16),
                      handletextpad=0.4, columnspacing=1.2)
    fig.supxlabel('Training steps [thousands]', y=0.0, fontsize=7.5)
    fig.text(0.9, -0.03, 'One line per training seed', ha='right', va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/diagnostics', f'training_acc{acceleration}')
    plt.close(fig)


def fig_overfitting(runs, out):
    """
    How far each condition's validation SSIM falls between its best evaluation and the last
    step, the mean over the training seeds, with the step of the best: a row per network and
    acceleration, a column per number of training subjects.
    """
    plt = svf.paper_style()
    fig, axes = plt.subplots(len(CELLS), len(N_SUBJECTS), figsize=(svf.COL2, 4.9), sharey=True,
                             sharex='row', gridspec_kw=dict(wspace=0.2, hspace=0.3))
    for row, (model, acceleration) in enumerate(CELLS):
        for col, n in enumerate(N_SUBJECTS):
            ax = axes[row, col]
            for y, (condition, text, color, _) in enumerate(NETS):
                curves = [[h['val_ssim'] for h in run['history']]
                          for _, run in sorted(runs[model, condition, acceleration, n].items())]
                steps = [run['history'][int(np.argmax(c))]['step'] // 1000
                         for c, (_, run) in zip(curves, sorted(
                             runs[model, condition, acceleration, n].items()))]
                fall = np.mean([max(c) - c[-1] for c in curves])
                ax.barh(y, fall, height=0.62, color=color)
                ax.annotate(f"{fall:.3f}, best at {', '.join(f'{s}k' for s in steps)}",
                            (fall, y), xytext=(3, 0), textcoords='offset points', va='center',
                            fontsize=6.5, color=color)
            ax.set_yticks(range(len(NETS)), [text for _, text, _, _ in NETS])
            ax.invert_yaxis()
            ax.tick_params(axis='y', length=0)
            ax.locator_params(axis='x', nbins=4)
            if row == 0:
                ax.set_title(svf.subjects(n))
        axes[row, 0].set_xlim(0, 3.2 * max(p.get_width() for ax in axes[row] for p in ax.patches))
        axes[row, 0].set_ylabel(f'{NAMES[model]}\n{acceleration}×')
    fig.supxlabel('Validation SSIM lost between the best evaluation and the last step', y=0.02,
                  fontsize=7.5)
    svf.save(fig, f'{out}/diagnostics', 'overfitting')
    plt.close(fig)


def fig_full_data(runs, data_dir, out):
    """
    All training subjects: each augmentation's validation SSIM against no augmentation's at the
    same step, over the training, with the passes over the training slices the steps make.
    """
    plt = svf.paper_style()
    n = N_SUBJECTS[-1]
    fig, axes = plt.subplots(2, 2, figsize=(svf.COL2, 3.9), sharex=True,
                             gridspec_kw=dict(wspace=0.28, hspace=0.24))
    for ax, (model, acceleration) in zip(axes.ravel(), CELLS):
        none = runs[model, 'none', acceleration, n][0]['history']
        ax.axhline(0, color=svf.NONE_COLOR, lw=1.2, label=NETS[0][1])
        for condition, text, color, marker in AUGMENTED:
            history = runs[model, condition, acceleration, n][0]['history']
            ax.plot([h['step'] / 1000 for h in history],
                    [h['val_ssim'] - h0['val_ssim'] for h, h0 in zip(history, none)], '-',
                    marker=marker, color=color, ms=3.2, lw=1.2, mec='white', mew=0.4, label=text)
        ax.set_title(f'{NAMES[model]}, {acceleration}×', loc='left', fontsize=7.5)
        ax.xaxis.set_major_locator(plt.MultipleLocator(4))
        svf.grid(ax, 'y')
    axes[0, 0].legend(loc='lower left', ncol=len(NETS), bbox_to_anchor=(0.0, 1.14),
                      handletextpad=0.4, columnspacing=1.2)
    fig.supxlabel('Training steps [thousands]', y=0.0, fontsize=7.5)
    fig.supylabel('Validation SSIM against no augmentation', x=0.02, fontsize=7.5)
    files = scans('train', data_dir)
    scan_slices = len(example(data_dir, CONTRASTS[0][0], 'train')[1])
    passes = lambda m: TRAIN['max_steps'] * TRAIN['batch'] / (
        m * scan_slices * sum(map(len, files.values())) / len(files))
    fig.text(0.9, -0.04, f"{TRAIN['max_steps']} steps of {TRAIN['batch']} slices pass "
             + ', '.join(f'{passes(m):.0f} times over {svf.subjects(m)}' for m in N_SUBJECTS),
             ha='right', va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/diagnostics', 'full_data')
    plt.close(fig)


def fig_long(runs, out, acceleration=8):
    """
    All training subjects over five times the grid's steps: the validation SSIM without
    augmentation and with Augmentrum, with each run's test SSIM. Drawn once the runs are scored.
    """
    n = N_SUBJECTS[-1]
    nets = (NETS[0], NETS[3])
    if not all(test_ssim(runs, model, c, acceleration, n) for model in MODELS
               for c, _, _, _ in nets):
        return
    plt = svf.paper_style()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(svf.COL2, 2.5),
                             gridspec_kw=dict(wspace=0.28))
    for ax, model in zip(axes, MODELS):
        for condition, text, color, _ in nets:
            run = runs[model, condition, acceleration, n][0]
            ax.plot([h['step'] / 1000 for h in run['history']],
                    [h['val_ssim'] for h in run['history']], color=color, lw=1.2,
                    label=f"{text}, test SSIM {run['ssim'].mean():.4f}")
        ax.axvline(TRAIN['max_steps'] / 1000, color=svf.REF, lw=0.8, ls=':')
        ax.set_title(f'{NAMES[model]}, {acceleration}×', loc='left', fontsize=7.5)
        ax.set_ylabel('Validation SSIM')
        ax.legend(loc='lower right', handlelength=1.2)
        svf.grid(ax, 'y')
    fig.supxlabel('Training steps [thousands]', y=-0.04, fontsize=7.5)
    fig.text(0.9, -0.1, f'Trained on {svf.subjects(n)}, one training seed; dotted: where the '
             "grid's runs end", ha='right', va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/diagnostics', 'long_training')
    plt.close(fig)


@torch.no_grad()
def fig_reconstructions(runs, grid_dir, data_dir, out, model='varnet', acceleration=8, n=1,
                        size=64):
    """
    A test slice of every contrast as each condition's network reconstructs it (*model* trained
    on *n* subjects, the first training seed): the middle slices of the test subject whose SSIM,
    averaged over the conditions, is the median. Per contrast, above, the window of *size* pixels
    in which the zero-filled input errs most and, below, the fully sampled image with that window
    beside every image's absolute error on one scale, with the slice's SSIM.
    """
    plt = svf.paper_style()
    cell = [(c, text, color) for c, text, color, _ in NETS
            if 0 in runs.get((model, c, acceleration, n), {})]
    if not cell:
        return
    order = np.argsort(np.mean([runs[model, c, acceleration, n][0]['ssim'] for c, _, _ in cell], 0))
    subject = sorted(scans('test', data_dir))[order[len(order) // 2]]
    nets = []
    for condition, _, _ in cell:
        cfg = dict(model=model, condition=condition, acceleration=acceleration, n_subjects=n,
                   seed=0)
        nets.append(build(model))
        nets[-1].load_state_dict(torch.load(os.path.join(grid_dir, 'runs', run_id(cfg), 'best.pt'),
                                            map_location='cpu'))
    columns = [('Fully sampled', svf.INK), ('Zero-filled', svf.REF_TEXT)] + [
        (text, color) for _, text, color in cell]
    fig, axes = plt.subplots(2 * len(CONTRASTS), len(columns),
                             figsize=(svf.COL2, 2 * len(CONTRASTS) / len(columns) * svf.COL2 + 0.4),
                             gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for block, (contrast, label) in enumerate(CONTRASTS):
        name, k, lines = example(data_dir, contrast, 'test', subject)
        z = len(k) // 2
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        k0, mask, centre, target = (x[z:z + 1] for x in measure(ifft2c(k), [lines] * len(k),
                                                                acceleration, rng))
        images = [target[0], rss(ifft2c(k0))[0]] + [net(k0, mask, centre)[0] for net in nets]
        errors = [(image - target[0]).abs() for image in images]
        worst = F.avg_pool2d(errors[1][None, None], size, stride=8)[0, 0]
        r, c = (8 * int(i) for i in np.unravel_index(int(worst.argmax()), worst.shape))
        vmax = float(target.quantile(0.999))
        e_max = max(float(e.quantile(0.999)) for e in errors[2:])
        above, below = axes[2 * block], axes[2 * block + 1]
        for col, ((text, color), image, error) in enumerate(zip(columns, images, errors)):
            show(above[col], image[r:r + size, c:c + size], vmax)
            if block == 0:
                above[col].set_title(text, color=color, fontweight='bold', fontsize=6.5, pad=3)
            if col:
                show(below[col], 100 * error / vmax, 100 * e_max / vmax, cmap='magma')
                below[col].text(0.04, 0.04, f'SSIM {float(ssim(image[None], target)):.3f}',
                                transform=below[col].transAxes, color='white', fontsize=6.5)
        show(below[0], target[0], vmax)
        below[0].add_patch(plt.Rectangle((c, r), size, size, fill=False, ec='white', lw=0.7))
        above[0].set_ylabel(f'{label}\nenlarged')
        below[0].set_ylabel('Error')
        box = below[-1].get_position()
        bar = fig.colorbar(below[-1].images[0],
                           cax=fig.add_axes([box.x1 + 0.012, box.y0, 0.012, box.height]))
        bar.set_label('Error [% of the maximum]', fontsize=6.5)
        bar.ax.tick_params(labelsize=6.5, length=2)
    fig.text(0.5, 0.095, f'{NAMES[model]}, {acceleration}×, trained on {svf.subjects(n)}; test '
             f'subject {subject}, middle slices', ha='center', va='top', color=svf.REF_TEXT)
    svf.save(fig, f'{out}/examples', f'reconstructions_{model}_acc{acceleration}_n{n}')
    plt.close(fig)


def figures(args):
    """The qualitative figures and, of the runs 'test' has scored, the grid's."""
    torch.manual_seed(0)
    for fig in (fig_conditions, fig_transforms, fig_example, fig_interpolation, fig_noise,
                fig_recipes):
        fig(args.data_dir, args.figures)
    runs = grid_runs(args.out)
    for fig in (fig_subjects, fig_gain, fig_versus, fig_scores, grid_table, fig_overfitting):
        fig(runs, args.figures)
    fig_full_data(runs, args.data_dir, args.figures)
    for acceleration in CENTRE:
        fig_training(runs, acceleration, args.figures)
    for model, acceleration in CELLS:
        fig_contrasts(runs, model, acceleration, args.figures)
    for model in MODELS:
        for n in N_SUBJECTS:
            fig_reconstructions(runs, args.out, args.data_dir, args.figures, model, n=n)
    more = {part: grid_runs(os.path.join(args.more, part))
            for part in ('long', 'ladder', 'transforms')}
    fig_rows({**runs, **more['ladder']}, RANGES, N_SUBJECTS, 'ranges', args.figures)
    fig_rows({**runs, **more['transforms']}, SINGLE, N_SUBJECTS[:2], 'single_transforms',
             args.figures)
    fig_long(more['long'], args.figures)


#**********#
#   main   #
#**********#
def main(argv=None):
    ap = argparse.ArgumentParser(description='The augmentation ablation on MRI (M4Raw).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for name, text in (('train', 'one run'), ('grid', 'every run, one after another')):
        p = sub.add_parser(name, help=text)
        if name == 'train':
            p.add_argument('--model', required=True, choices=list(MODELS))
            p.add_argument('--condition', required=True,
                           choices=CONDITIONS + tuple(ONLY) + tuple(RECIPES)[1:])
            p.add_argument('--acceleration', type=int, required=True, choices=list(CENTRE))
            p.add_argument('--n-subjects', type=int, required=True, help='training subjects')
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--max-steps', type=int, default=TRAIN['max_steps'])
        p.add_argument('--eval-every', type=int, default=TRAIN['eval_every'])
        p.add_argument('--batch', type=int, default=TRAIN['batch'], help='slices per step')
        p.add_argument('--workers', type=int, default=TRAIN['workers'], help='scan readers')
        p.add_argument('--data-dir', default=DATA_DIR, help='the unpacked multicoil folders')
        p.add_argument('--out', default=OUT)
        p.add_argument('--device', default=device)

    p = sub.add_parser('test', help="every finished run on the test subjects' scans")
    p.add_argument('--data-dir', default=DATA_DIR, help='the unpacked multicoil folders')
    p.add_argument('--out', default=OUT)
    p.add_argument('--device', default=device)

    p = sub.add_parser('figures', help="the qualitative figures and the grid's")
    p.add_argument('--data-dir', default=DATA_DIR, help='the unpacked multicoil folders')
    p.add_argument('--out', default=OUT, help="the grid's output")
    p.add_argument('--more', default=MORE, help="the second ablation's output")
    p.add_argument('--figures', default=FIGURES)

    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    {'train': lambda a: train(vars(a)), 'grid': grid, 'test': test,
     'figures': figures}[args.cmd](args)


if __name__ == '__main__':
    main()
