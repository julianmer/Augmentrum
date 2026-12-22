####################################################################################################
#                                       train_deep_er.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-11                                                                              #
#                                                                                                  #
# Purpose: Train a Deep-ER-style joint-domain reconstruction network on MRSI Challenge simulated   #
#          data, with Augmentrum supplying the whole forward model on the fly: coil synthesis,     #
#          macromolecules, spectral and spatial augmentation, undersampling (ECCENTRIC stack,      #
#          true-3D cones or shells, 3-D Cartesian) and noise. The ablation layers each spatial     #
#          transform, all of them, and extra noise on the three spectral arms.                     #
#                                                                                                  #
# The network is an original implementation of the published architecture — Weiser et al.,         #
# "Deep-ER: Deep Learning ECCENTRIC Reconstruction for fast high-resolution neurometabolic         #
# imaging", NeuroImage 309:121045 (2025), building on the Interlacer of Singh et al. (2022):       #
# recurrent layers holding a multi-coil k-space branch and a coil-combined image branch, joined    #
# by learnable mixing and coil-sensitivity-aware domain transfer, trained per FID timepoint        #
# with an MSE + (1 - SSIM) image loss. No upstream code is used or required.                       #
#                                                                                                  #
# The whole ablation, from the repository root — the default, no arguments needed:                 #
#     python scripts/train_deep_er.py                                                              #
# It downloads the data once (~170 GB), trains all 30 conditions on every visible GPU, one run     #
# per GPU at a time, resumes interrupted runs, skips finished ones, and collects every test        #
# result in <out-dir>/summary.csv. Defaults are set for an A100 (bf16, subjects on the GPU).       #
# Not converged (see each run's log.csv)? Run it again with a larger --steps: every run resumes    #
# from its checkpoint up to the new budget and is tested again.                                    #
#                                                                                                  #
# One run, or a look before training:                                                              #
#     python scripts/train_deep_er.py --arm augmentrum --spatial all --noise                       #
#     python scripts/train_deep_er.py --dry-run                                                    #
#     python scripts/train_deep_er.py --bench 50          (or --tune: compare the speed options)   #
#     python scripts/train_deep_er.py --figures           (the paper's figures from the runs)      #
# Needs wandb for --wandb, beside augmentrum's torch extra.                                        #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from augmentrum.augmentation import (Macromolecules, LineBroadening,
                                     FrequencyShift, PhaseShift, ZeroFill)
from augmentrum.augmentation.noise import Noise
from augmentrum.augmentation.spatial_augmentations import SpatialAugmentations
from augmentrum.core import Backend
from augmentrum.core.base_module import BaseModule, Tap
from augmentrum.core.pipeline import AugmentationPipeline, child_seed
from augmentrum.dataset.mrsi_challenge import MRSIChallengeData, MRSIChallengeDataModule
from augmentrum.processing.domain import Domain
from augmentrum.sampling.coil_sampling import Birdcage, CoilSampler
from augmentrum.sampling.kspace_sampling import KspaceUndersampling
from nifti_mrs_plus.random import SeedGenerator


####################################################################################################
#                                     experiment configuration                                     #
####################################################################################################
#                                                                                                  #
# Everything an experiment defines lives in this block — nothing below it needs touching:          #
#                                                                                                  #
#   1. TRAJECTORIES      how k-space is sampled                        (picked with --trajectory)  #
#   2. ARMS              the spectral augmentations                    (picked with --arm)         #
#   3. SPATIAL           sizes of the spatial transforms               (picked with --spatial)     #
#   4. RANGES            per-batch sampling ranges for module parameters                           #
#   5. EVALUATION        the fixed validation and test inputs, the same for every run              #
#   6. build_pipeline    the COMPLETE chain, every step visible                                    #
#                                                                                                  #
# To change something: edit here, then look before training with                                   #
#   python scripts/train_deep_er.py --preview --arm augmentrum --spatial all --noise               #
#                                                                                                  #
####################################################################################################

#: How k-space is sampled — the --trajectory axis. Values are
#: KspaceUndersampling arguments; shot counts are measured Nyquist points.
TRAJECTORIES = {
    # the published Deep-ER/ECCENTRIC acquisition: 2-D eccentric circles per
    # phase-encoded kz partition, prospective center-crossing acceleration
    # (Klauser et al. 2024, the 64 x 64 x 31 protocol Deep-ER uses: circles of radius n / (8 FoV),
    # a quarter of kmax, 51 samples each, centres at uniform polar coordinates, under 5 % of them
    # through the centre, 4072 of them on the spherical stack; acceleration keeps those and a
    # random share of the rest), gridded with Deep-ER's Voronoi density compensation and without
    # its Hamming filter: the challenge's data carry no window (dataset paper, section 2.10), and
    # the filter took 80 % of the noise out of the input
    'eccentric-stack': dict(trajectory='stack_of_eccentric',
                            undersampling='center_crossing',
                            traj_params={'n_shots': 191, 'radius_frac': 0.25,
                                         'samples_per_shot': 51, 'center_frac': 0.04,
                                         'spherical': True},
                            dcf='voronoi', hamming=False),
    # true 3-D readouts, undersampled across all three axes
    'cones-3d':  dict(trajectory='cones_3d_rosette', undersampling='shell_based',
                      traj_params={'n_shots': 2048}, undersample_axes=(0, 1, 2)),
    'shells-3d': dict(trajectory='concentric_shells_3d', undersampling='stride',
                      traj_params={'n_shells': 32}, undersample_axes=(0, 1, 2)),
    # variable-density random mask over all three axes
    'cartesian-3d': dict(undersample_axes=(0, 1, 2)),
}

#: The spectral arms the spatial ablation is layered on: none is Deep-ER's training without any
#: augmentation, native its global phase, augmentrum ours, macromolecules included (the test
#: truth, 'meta+mm+baseline', carries them).
ARMS = {
    'none':       [],
    'native':     [PhaseShift],
    'augmentrum': [Macromolecules, LineBroadening, FrequencyShift, PhaseShift],
}

#: Spatial transforms, each an ablation condition on its own; --spatial all
#: draws every one. Sizes are what a head plausibly does in the scanner:
#: in-plane (axial) rotation only, left-right flips only.
SPATIAL_KINDS = ('translation', 'rotation', 'zoom', 'anisotropic', 'shear', 'flip')
SPATIAL = dict(
    prob=0.5,                 # each transform, independently, per pull
    translation_frac=0.05,    # shifts by up to 2.5 % of the axis length (~4.5 mm in x)
    max_z_angle_deg=15.0,     # in-plane rotation about z
    zoom_min=0.9, zoom_max=1.1,
    shear_max=0.05,
)
#: Deep-ER's own training augmentation (Weiser et al. 2025, 2.4), --paul: every pull a rotation
#: of up to 0.3 rad about a random axis, a translation of up to 20 mm per axis and a scaling of
#: +-20 % per axis, in image space (the reconstructed input and the target alike).
PAUL = dict(
    kinds=('rotation3d', 'translation', 'anisotropic'), prob=1.0,
    max_random_angle_deg=float(np.degrees(0.3)), translation_mm=20.0,
    zoom_min=0.8, zoom_max=1.2,
)
#: The interpolation control (spatial_ablation.py's shift): a translation within a voxel in every
#: pull (up to 1/128 of each axis: half a voxel in plane, a quarter through it), which smooths
#: the scan as any warp does and leaves the geometry alone.
SHIFT = dict(kinds=('translation',), prob=1.0, translation_frac=1 / 64)
#: The challenge's matrix, for the translation in millimetres.
MATRIX = (64, 64, 32)

#: Per-batch sampling ranges — keys match module constructor arguments;
#: parameters not listed keep their constructor values.
RANGES = dict(
    zero_order_deg=(-180.0, 180.0),   # global receiver phase
    lb_hz=(0.0, 4.0),                 # broadening ON TOP of the sim's linewidth
    shift_hz=(-10.0, 10.0),           # B0 drift
    mm_scale=(0.05, 0.25),            # macromolecule amplitude vs signal max
)
#: --noise: extra noise in the coil images before the acquisition, one realisation in the input
#: and the target alike (Deep-ER's own k-space noise), drawn per pull, as the SD per image
#: component it gives the coil-combined input (put into the coil images by COIL_PER_IMAGE_SIGMA).
INPUT_NOISE = (0.0, 2.0e-3)
#: --fixed-scans: one acquired scan per training subject, as in vivo data would be: its receive
#: array, noise, baseline, trajectory and undersampling pattern are drawn once, from this root seed
#: and the subject's index, where the chain otherwise draws them anew in every pull.
SCAN_SEED = 1
#: --free: the parts of a fixed scan that can be drawn anew every pull all the same.
FREE = ('noise', 'baseline', 'coils')

#: Fixed validation and test inputs: one root seed, one acceleration each and
#: evenly spaced timepoints, independent of the run's own seed and condition.
EVALUATION = dict(
    seed=0,
    trajectory=100,                 # none of the training bank's, nor a fixed scan's own
    val_acc=4.0, val_timepoints=8,
    test_acc=(2.0, 4.0, 6.0), test_timepoints=32,
    input_noise=1.0e-3,             # the challenge's own noise in every input (ACQUISITION_SIGMA)
)
#: The challenge's own noise per point and coil, real and imaginary each (TestSub1: all - meta -
#: mm - baseline - nuisance): --target noisy puts it in the coil images.
ACQUISITION_SIGMA = 1.0e-3
#: k-space noise per image-component noise of the fully sampled reconstruction, without a window
#: as the challenge's: 4.92e-4 gives 1.0e-3 (results/deep_er/tests/voronoi_calibration.py).
K_PER_IMAGE_SIGMA = 0.492
#: Coil-image noise per image-component noise of the fully sampled reconstruction, alike.
COIL_PER_IMAGE_SIGMA = 1.107


#: ChallengeBaseline's peak per voxel over the voxel's spectral peak: the release's test baselines
#: span 0.052-0.173 of their metabolites + MM (5th-95th percentile, TestSub10).
BASELINE_FRAC = (0.045, 0.18)

#: Undersampling patterns per trajectory and acceleration, as Deep-ER trains on its 3T data
#: (dataloaderBatchNonCart.py: "acc_ind = random.randint(0,4)"); each pattern's Voronoi weights are
#: built once.
PATTERNS = 5

#: The challenge's macromolecules of every contest subject, which the release ships only inside xtAll
#: (--challenge-mm builds them): the two spectral shapes and per subject their coefficient maps.
MM_DIR = 'data/mrsi_challenge_mm'

#: One subject's metabolite signal as complex64: 64 x 64 x 32 x 384 x 8 bytes.
POOL_GB_PER_SUBJECT = 0.403


def spectral_steps(arm: str):
    """The arm's spectral modules; object-level, in input AND target."""
    return [module() for module in ARMS[arm]]


def build_pipeline(args, device, keep_all: bool = False) -> AugmentationPipeline:
    """
    The complete training chain, every step visible.

    The timepoints are drawn right after the spectral modules, which need the
    whole FID. Every later step acts on each timepoint alike — the warp per
    channel, the coils voxel by voxel, the k-space mask the same for every
    spectral point — so only the drawn ones go through them. keep_all
    passes the whole FID on (the preview).

    --fixed-scans makes the chain a training set of one acquired scan per
    subject: its baseline, coils, noise, trajectory and (without --free-masks)
    mask are the subject's own in every pull (SCAN_SEED), and the spatial
    transforms act on the noisy scan before the acquisition, as augmentation
    of acquired data can (MRAugment, Fabian et al. 2021), not on the object.
    """
    kinds = SPATIAL_KINDS if args.spatial == 'all' else \
        (() if args.spatial == 'none' else (args.spatial,))
    field = FieldMap(args.data_dir, subjects(args)['train'], 'clean')
    scans = field if args.fixed_scans else None
    if scans is not None and args.target != 'noisy':
        raise ValueError("--fixed-scans trains on acquired scans, whose noise is in the target: "
                         "--target noisy.")
    augmentrum = SHIFT if args.spatial == 'shift' else \
        (dict(kinds=kinds, **SPATIAL) if kinds else None)
    paul = PAUL if args.paul else None
    augmentrum, paul = (kw and dict(kw, interpolation=args.interpolation)
                        for kw in (augmentrum, paul))
    # --swap: Deep-ER's transforms before the coils, Augmentrum's after the reconstruction
    before, after = (paul, augmentrum) if args.swap else (augmentrum, paul)
    sampler = TimepointSampler(None if keep_all else args.n_timepoints)
    coil_kwargs = dict(mode='synthesize', n_coils=args.n_coils, source=CachedBirdcage())
    # --free: these parts of the scan are drawn anew every pull, as without --fixed-scans
    kept = {part: None if part in args.free else scans for part in FREE}
    coils = ScanCoils(scans, **coil_kwargs) if kept['coils'] is not None else \
        CoilSampler(seed=args.seed, **coil_kwargs)
    acquisition = acquisition_step(args, (args.acc_low, args.acc_high), scans=scans,
                                   free_masks=args.free_masks, field=field)
    spatial = [SpatialTransforms(field=field, **before)] if before else []
    scan_spatial = []
    if scans is not None and spatial:                 # on the acquired scan, not the object
        spatial, scan_spatial = [], [ScanTransforms(coils, field=field, **before)]
    noise = [ScanNoise(scans, sampler)] if kept['noise'] is not None else acquisition_noise(args)

    steps = [
        field,                                                    # its B0 map (make_batch)
        ToDevice(device),                                         # 0. one volume to the GPU,
        ChallengeMM(field),                                       #    the challenge's MM added
        ChallengeBaseline(scans=kept['baseline']),                           #    and its baseline
        *spectral_steps(args.arm),                                # 1. augment the spectra
        sampler,                                                  # 2. keep what is trained on
        *spatial,                                                 # 3. augment the object
        coils,                                                    # 4. receive array
        *noise,                                                   # 5. --target noisy: in both
        *scan_spatial,                                            #    --fixed-scans: the scan
        acquisition,                                              # 6. TARGET (--target),
                                                                  #    INPUT undersampled
        *([ImageSpaceTransforms(acquisition, coils, field=field,  # 7. --paul: both, as
                                **after)] if after else []),      #    reconstructed
    ]
    if args.crop_t:                                               # debug: shorter FID
        steps.insert(1, ZeroFill(target_pts=args.crop_t))

    return AugmentationPipeline(steps, user_kwargs=dict(RANGES))


def acquisition_noise(args, seed=None):
    """
    --target noisy: the acquisition's own noise in the coil images, so in
    the target and in the input alike, as in Deep-ER, whose target is the
    fully sampled reconstruction of the data the input is undersampled
    from. --target clean puts it into the input's samples only. *seed* pins
    the noise.
    """
    return [Noise(sigma=ACQUISITION_SIGMA, seed=seed)] if args.target == 'noisy' else []


def scan_rng(scans: 'FieldMap', *key) -> SeedGenerator:
    """
    The draws of the pull's subject's own scan (--fixed-scans): a child of
    SCAN_SEED by the subject's index and *key*, so every pull of the subject
    draws the same.
    """
    return SeedGenerator(child_seed(SCAN_SEED, (int(scans.index_[0]), *key)))


def eval_pipeline(args, device, field: 'FieldMap', n_timepoints: int, acc: float,
                  add_mm: bool) -> AugmentationPipeline:
    """
    The fixed chain for validation and test: no augmentation, one acceleration,
    the challenge's own noise in the input whatever the run trained with.

    A FID built in pulls of timepoints keeps one acquisition (trajectory,
    mask, coils) but gets new noise in every pull, seeded by its first
    timepoint and its subjects: with the root seed alone every pull drew the
    same noise, which repeats along the FID and puts spurious lines into the
    spectra, and every subject the same noise as the others.
    """
    noise_seed = None if np.isscalar(n_timepoints) else int(np.random.SeedSequence(
        [EVALUATION['seed'], int(np.asarray(n_timepoints)[0]),
         *' '.join(field.names).encode()]).generate_state(1)[0])
    steps = [
        field,
        ToDevice(device),
        *([ChallengeMM(field), ChallengeBaseline(seed=EVALUATION['seed'])] if add_mm else []),
        TimepointSampler(n_timepoints, evenly=True),
        CoilSampler(mode='synthesize', n_coils=args.n_coils, source=CachedBirdcage()),
        Tap(name='truth'),                    # the noise-free signal, for the figures
        *acquisition_noise(args, seed=noise_seed),
        acquisition_step(args, acc, traj_seed=EVALUATION['trajectory'],
                         sigma_k=EVALUATION['input_noise'] * K_PER_IMAGE_SIGMA, seed=noise_seed,
                         field=field),
    ]
    return AugmentationPipeline(steps)


def acquisition_step(args, accelerations, traj_seed=None, sigma_k=None,
                     seed=None, scans: 'FieldMap' = None,
                     free_masks: bool = False, field: 'FieldMap' = None) -> 'Acquisition':
    """
    The acquisition. Its trajectory and mask are placed anew on every call unless it
    gets a seed of its own: training leaves them free, the fixed sets pin them, and
    *scans* (--fixed-scans) makes them the pull's subject's own, the mask too unless
    *free_masks*.
    *sigma_k* replaces the run's noise, --noise's included, with k-space noise on the input's
    samples; *seed* pins that noise.
    """
    trajectory = dict(TRAJECTORIES[args.trajectory])
    if traj_seed is not None and 'traj_params' in trajectory:
        trajectory['traj_params'] = dict(trajectory['traj_params'], seed=traj_seed)
    return Acquisition(
        accelerations,
        shared_sigma=tuple(s * COIL_PER_IMAGE_SIGMA for s in INPUT_NOISE)
        if args.noise and sigma_k is None else (0.0, 0.0),
        trajectories=0 if traj_seed is not None else args.trajectories,
        patterns=PATTERNS if traj_seed is None and args.trajectories else 0,
        band_target=args.target == 'truth',
        ksp_mode='cartesian' if 'trajectory' not in trajectory else args.ksp_mode,
        noise_sigma_k=0.0 if args.target == 'noisy' else
        args.noise_sigma_k if sigma_k is None else sigma_k,
        pixdim=MRSIChallengeDataModule.VOXEL_MM,
        us_seed=traj_seed, seed=seed, scans=scans, free_masks=free_masks, field=field,
        **trajectory,
    )


#**************************************************************************************************#
#                                       Class Acquisition                                          #
#**************************************************************************************************#
#                                                                                                  #
# One acquisition: the fully sampled scan (the target) and its undersampled reconstruction.        #
#                                                                                                  #
#**************************************************************************************************#
class Acquisition(KspaceUndersampling):
    """
    One acquisition: the fully sampled scan (the target) and its undersampled reconstruction.

    Deep-ER's target is the fully sampled scan the input is undersampled
    from, reconstructed by TGV-ER, an iterative reconstruction. With
    *band_target* the target is what a perfect reconstruction of that scan
    gives: the module's noise-free input restricted to the k-space the
    trajectory covers. Otherwise it is the scan's own fully sampled
    reconstruction, sharing the input's trajectory, drawn per call from a
    bank of *trajectories* seeds (a training set of as many scans; 0 places
    the circles anew every call) unless the trajectory has a seed of its
    own. The acceleration is an integer drawn uniformly from *accelerations*
    (Deep-ER's AF in [1, 6]), or that one value; the dropped shots are one of
    *patterns* per trajectory and acceleration (Deep-ER's 3T data: five), or
    drawn anew every call with 0. Noise of the module's own (--noise-sigma-k) goes into
    the input's samples only; *shared_sigma* draws --noise's level per call
    for the coil images, a realisation in the target and the input alike.
    The target is kept in "last_target_". A *seed* pins the module's own draws
    (its noise), which a pipeline seed then leaves alone. *scans* (a FieldMap,
    --fixed-scans) makes the trajectory and the mask the pull's subject's own,
    the same in every pull; with *free_masks* the trajectory alone, and the
    dropped shots are drawn anew every call (retrospective undersampling).
    """

    def __init__(self, accelerations, shared_sigma=(0.0, 0.0), trajectories: int = 0,
                 patterns: int = 0, band_target: bool = False, seed=None,
                 scans: 'FieldMap' = None, free_masks: bool = False,
                 field: 'FieldMap' = None, **kwargs):
        super().__init__(acceleration_factor=1.0, **kwargs)
        self.accelerations = accelerations
        self.shared_sigma = shared_sigma
        self.trajectories = trajectories
        self.patterns = patterns
        self.band_target = band_target
        self.scans, self.free_masks, self.field = scans, free_masks, field
        self.last_target_ = None

    @staticmethod
    def band_limited(volumes):
        """
        "(B, X, Y, Z, ...)" volumes restricted to the k-space ellipsoid the
        spherical ECCENTRIC stack covers: in-plane to Nyquist, each partition's
        disk shrinking with the sphere's cross-section.
        """
        axes, grid = (1, 2, 3), volumes.shape[1:4]
        k = torch.meshgrid(*(2 * torch.fft.fftfreq(n, device=volumes.device) for n in grid),
                           indexing='ij')
        inside = (k[0] ** 2 + k[1] ** 2 + k[2] ** 2 <= 1).view(1, *grid, *[1] * (volumes.dim() - 4))
        return torch.fft.ifftn(torch.fft.fftn(volumes, dim=axes) * inside, dim=axes)

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        rng = self.rng.numpy_rng()
        if self.scans is not None:                        # the subject's own scan
            self.traj_params['seed'] = int(self.scans.index_[0])
        elif self.trajectories:
            self.traj_params['seed'] = int(rng.integers(self.trajectories))
        kwargs = dict(kwargs, acquisition_seed=self._acquisition_seed(kwargs))
        if np.isscalar(self.accelerations):
            acc = float(self.accelerations)
        else:
            lo, hi = (int(round(a)) for a in self.accelerations)
            acc = float(rng.integers(lo, hi + 1))
        if self.scans is not None:
            pattern = int(rng.integers(2 ** 31 - 1)) if self.free_masks else 0
        elif self.patterns:
            pattern = int(rng.integers(self.patterns))
        if self.scans is not None or self.patterns:
            self.us_params['seed'] = int(np.random.SeedSequence(
                [self.traj_params['seed'], int(acc), pattern]).generate_state(1)[0])
        sigma_k = self.noise_sigma_k
        self.acceleration_factor, self.noise_sigma_k = 1.0, 0.0
        try:
            clean = data_array
            if self.shared_sigma[1]:
                sigma, shape = float(rng.uniform(*self.shared_sigma)), tuple(clean.shape)
                data_array = clean + sigma * torch.complex(self.rng.normal(shape, like=clean),
                                                           self.rng.normal(shape, like=clean))
            if self.band_target:             # in the brain alone, as Deep-ER's loss is
                brain = self.field.mask_.to(data_array.device) > 0.5
                self.last_target_ = self.band_limited(data_array) * brain.view(
                    *brain.shape, *[1] * (data_array.dim() - 4))
            else:
                self.last_target_, _ = super().process_tensor(data_array, water_array, backend,
                                                              **kwargs)
            self.acceleration_factor = acc
            self.noise_sigma_k = sigma_k
            return super().process_tensor(data_array, water_array, backend, **kwargs)
        finally:
            self.acceleration_factor, self.noise_sigma_k = 1.0, sigma_k


#**************************************************************************************************#
#                                        Class FieldMap                                            #
#**************************************************************************************************#
#                                                                                                  #
# The B0 map of the subject a pull comes from, warped with the object by the spatial steps.        #
#                                                                                                  #
#**************************************************************************************************#
class FieldMap(BaseModule):
    """
    The B0 map of the subject a pull comes from, warped with the object by the spatial steps.

    Deep-ER's pipeline corrects B0 on the coil-combined image, before the
    network (Weiser et al. 2025, suppl.: "a frequency shift map [...] applied
    on the coil combined MRSI image"); make_batch does it with "phasor". The
    challenge ships each subject's map in Hz, its signals carrying
    exp(+2i pi B0 t) on its own time axis, which starts at the acquisition
    delay. The pool records which of *names* a pull holds.
    """

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    MASKS = 'pass'

    def __init__(self, data_dir, names, signal: str):
        super().__init__()
        aux = [MRSIChallengeDataModule(data_dir).read_aux(name, signal) for name in names]
        self.names = tuple(names)
        self.maps = torch.as_tensor(np.stack([a['B0map'] for a in aux]), dtype=torch.float32)
        self.masks = torch.as_tensor(np.stack([a['brainMask'] for a in aux]), dtype=torch.float32)
        self.t = torch.as_tensor(aux[0]['t'], dtype=torch.float64)
        self.last_, self.mask_, self.index_ = None, None, None

    def process_tensor(self, data_array, water_array=None, backend=None, pool_origin=None,
                       **kwargs):
        self.index_ = torch.as_tensor(pool_origin.indices).cpu()
        self.last_ = self.maps[self.index_].to(data_array.device)      # (B, X, Y, Z)
        self.mask_ = self.masks[self.index_].to(data_array.device)
        return data_array, water_array

    def phasor(self, timepoints, device):
        """exp(-2i pi B0 t) of the pull's volume at *timepoints*, (n, X, Y, Z): its B0 undone."""
        t = self.t[torch.as_tensor(np.asarray(timepoints))].to(self.last_.device)
        angle = -2.0 * np.pi * t.view(-1, 1, 1, 1) * self.last_[0].double()
        return torch.polar(torch.ones_like(angle), angle).to(device, torch.cfloat)


#**************************************************************************************************#
#                                       Class ChallengeMM                                          #
#**************************************************************************************************#
#                                                                                                  #
# Adds the challenge's own macromolecules of the subject a pull comes from.                        #
#                                                                                                  #
#**************************************************************************************************#
class ChallengeMM(BaseModule):
    """
    Adds the challenge's own macromolecules of the subject a pull comes from.

    The release ships them only inside xtAll; MM_DIR holds their two spectral
    shapes and each subject's coefficient maps (challenge_mm), with B0 undone,
    so they get the subject's B0 back here, as its metabolites carry it. The
    pull's subject is the one *field* (FieldMap, before the volume moves to
    the GPU) recorded. A shorter FID (--crop-t) keeps their first points.
    """

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    DOMAIN = Domain(spectral='time')
    MASKS = 'pass'

    def __init__(self, field: FieldMap):
        super().__init__()
        self.field = field
        self.shapes = torch.as_tensor(np.load(Path(MM_DIR) / 'shapes.npy')).to(torch.cfloat)  # (2, T)
        self.coefs = torch.as_tensor(np.stack([np.load(Path(MM_DIR) / f'{name}.npy')
                                               for name in field.names]))           # (S, 2, X, Y, Z)

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        dev, n = data_array.device, data_array.shape[-1]
        coefs = self.coefs[self.field.index_].to(dev)                   # the pull's subjects
        mm = torch.einsum('bkxyz,kt->bxyzt', coefs, self.shapes[:, :n].to(dev))
        angle = 2.0 * np.pi * self.field.last_.to(dev).double()[..., None] * self.field.t[:n].to(dev)
        return data_array + (mm * torch.polar(torch.ones_like(angle), angle)).to(data_array.dtype), \
            water_array


#**************************************************************************************************#
#                                    Class ChallengeBaseline                                       #
#**************************************************************************************************#
#                                                                                                  #
# Adds the challenge's spectral baseline, drawn anew in every voxel of the head.                   #
#                                                                                                  #
#**************************************************************************************************#
class ChallengeBaseline(BaseModule):
    """
    Adds the challenge's spectral baseline, drawn anew in every voxel of the head.

    The release ships it only with the test truth (xtBaseline); the dataset
    paper (section 2.9) gives its generator: a random walk over 1-6 ppm, pinned
    to zero at both ends, Gaussian steps of SD 0.05 at 50 points per ppm,
    confined to [-1, 1] and smoothed over 0.35-0.40 of its length. Its real
    spectrum is completed by its Hilbert transform into a causal FID, as the
    release's (all its energy in the first 20 points), without B0. Its peak
    over the voxel's spectral peak is drawn from BASELINE_FRAC. *scans* (a
    FieldMap, --fixed-scans) draws the pull's subject's own, the same in every pull.
    """

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    DOMAIN = Domain(spectral='time')
    MASKS = 'pass'

    def __init__(self, seed=None, scans: FieldMap = None):
        super().__init__()
        self.scans = scans

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        n, dev = data_array.shape[-1], data_array.device
        rng = self.rng if self.scans is None else scan_rng(self.scans, 1)
        ppm = torch.fft.fftshift(torch.fft.fftfreq(n, 1.0 / kwargs['sw_hz'], device=dev)) \
            / kwargs['sf_mhz'] + 4.7
        band = torch.nonzero((ppm >= 1.0) & (ppm <= 6.0)).flatten()
        peak = torch.fft.fft(data_array, dim=-1).abs().amax(dim=-1)              # (B, X, Y, Z)
        head = peak > 0
        v, m = int(head.sum()), len(band)
        sd = 0.05 * (50.0 / (m / 5.0)) ** 0.5            # a ppm of walk spreads as at 50 points
        walk = torch.cumsum(rng.normal((v, m), like=peak) * sd, dim=-1)
        walk = (walk - walk[:, -1:] * torch.arange(1, m + 1, device=dev) / m).clamp(-1.0, 1.0)
        width = int(round(float(rng.uniform((), low=0.35, high=0.40)) * m)) | 1
        walk = nn.functional.avg_pool1d(walk[:, None], width, stride=1, padding=width // 2)[:, 0]
        walk = walk / walk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        frac = rng.uniform((v, 1), like=peak, low=BASELINE_FRAC[0], high=BASELINE_FRAC[1])
        spectrum = torch.zeros(v, n, device=dev)
        spectrum[:, band] = walk * frac * peak[head][:, None]
        fid = torch.fft.ifft(torch.fft.ifftshift(spectrum, dim=-1), dim=-1)
        fid[:, n // 2 + 1:] = 0                            # causal: the analytic signal of the
        fid[:, 1:n // 2] *= 2                              # real spectrum
        out = data_array.clone()
        out[head] = out[head] + fid.to(data_array.dtype)
        return out, water_array


#**************************************************************************************************#
#                                        Class ToDevice                                            #
#**************************************************************************************************#
#                                                                                                  #
# Moves the batch to the training device, so the subject pool stays in host memory.                #
#                                                                                                  #
#**************************************************************************************************#
class ToDevice(BaseModule):
    """Moves the batch to the training device; the subject pool stays in host memory."""

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    MASKS = 'pass'

    def __init__(self, device='cuda'):
        super().__init__()
        self.device = torch.device(device)

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        move = lambda t: None if t is None else t.to(self.device)
        return move(data_array), move(water_array)


#**************************************************************************************************#
#                                     Class TimepointSampler                                       #
#**************************************************************************************************#
#                                                                                                  #
# Keeps the FID timepoints a batch trains on.                                                      #
#                                                                                                  #
#**************************************************************************************************#
class TimepointSampler(BaseModule):
    """
    Keeps the FID timepoints a batch trains on.

    Drawn: late, low-SNR timepoints with a decaying probability (full weight
    over the first quarter of the FID, tapering after), without replacement.
    evenly: n_timepoints fixed ones, evenly spaced over the whole FID.
    n_timepoints None keeps the whole FID; a sequence keeps exactly those timepoints.
    """

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    # FID timepoints: without it the planner leaves the spectra Macromolecules
    # works on in place, and this keeps frequency bins instead
    DOMAIN = Domain(spectral='time')

    def __init__(self, n_timepoints=None, evenly: bool = False, seed=None):
        super().__init__(seed=seed)
        self.n_timepoints = n_timepoints
        self.evenly = evenly
        self.last_timepoints_ = None

    def draw(self, n_total: int) -> np.ndarray:
        i = np.arange(n_total)
        prob = np.clip(i / n_total * (-2.0 / 3.0) + 7.0 / 6.0, 0.0, 1.0)
        prob /= prob.sum()
        return self.rng.numpy_rng().choice(
            n_total, size=min(self.n_timepoints, n_total), replace=False, p=prob)

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        n_total = int(data_array.shape[-1])
        if self.n_timepoints is None:
            self.last_timepoints_ = np.arange(n_total)
            return data_array, water_array
        if not np.isscalar(self.n_timepoints):
            keep = np.asarray(self.n_timepoints)
        elif self.evenly:
            keep = np.unique(np.round(np.linspace(0, n_total - 1, self.n_timepoints)).astype(int))
        else:
            keep = self.draw(n_total)
        self.last_timepoints_ = keep
        index = torch.as_tensor(keep, device=data_array.device)
        return torch.index_select(data_array, -1, index), water_array


#**************************************************************************************************#
#                                         Class ScanNoise                                          #
#**************************************************************************************************#
#                                                                                                  #
# The acquisition's noise of the pull's subject, one realisation per timepoint.                    #
#                                                                                                  #
#**************************************************************************************************#
class ScanNoise(BaseModule):
    """
    The acquisition's noise of the pull's subject, one realisation per timepoint.

    --fixed-scans: the noise --target noisy puts into the coil images, input and
    target alike, drawn per kept timepoint (*sampler*) from the subject's and the
    timepoint's seed, so every pull of the scan carries the same noise and a FID
    rebuilt from pulls has independent noise along it, as an acquired one.
    """

    SUPPORTED_BACKENDS = (Backend.PYTORCH,)
    DOMAIN = Domain(spectral='time')
    MASKS = 'pass'

    def __init__(self, scans: FieldMap, sampler: TimepointSampler,
                 sigma: float = ACQUISITION_SIGMA):
        super().__init__()
        self.scans, self.sampler, self.sigma = scans, sampler, sigma

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        shape = data_array.shape[:-1]                  # (B, X, Y, Z, C): the FID axis is last here

        def draw(t):
            rng = scan_rng(self.scans, 3, int(t))
            real, imag = (rng.normal(shape, like=data_array) for _ in range(2))
            return torch.complex(real, imag)

        noise = torch.stack([draw(t) for t in self.sampler.last_timepoints_], dim=-1)
        return data_array + self.sigma * noise.to(data_array.dtype), water_array


#**************************************************************************************************#
#                                     Class SpatialTransforms                                      #
#**************************************************************************************************#
#                                                                                                  #
# SpatialAugmentations restricted to the chosen transforms, with left-right flips only.            #
#                                                                                                  #
#**************************************************************************************************#
class SpatialTransforms(SpatialAugmentations):
    """
    SpatialAugmentations restricted to the chosen transforms.

    The draw is the parent's; a transform not chosen is set to identity in
    each spec, since the affine is built from the values, not the flags.
    rot90 is always off (the in-plane field of view is not square), a flip
    is left-right only, and the free 3-D rotation ('rotation3d', Deep-ER's
    own) is off unless chosen. A *translation_mm* replaces the parent's
    fraction of the axis length by millimetres on every axis. The *field*'s
    B0 map moves with the head.
    """

    def __init__(self, kinds=SPATIAL_KINDS, prob: float = 0.5,
                 translation_frac: float = 0.05, translation_mm: float = None,
                 max_z_angle_deg: float = 15.0, max_random_angle_deg: float = 0.0,
                 zoom_min: float = 0.9, zoom_max: float = 1.1, shear_max: float = 0.05,
                 interpolation: str = 'linear', field: FieldMap = None):
        super().__init__(dim=3, prob=prob,
                         translation_frac=1.0 if translation_mm else translation_frac,
                         max_z_angle_deg=max_z_angle_deg,
                         max_random_angle_deg=max_random_angle_deg,
                         zoom_min=zoom_min, zoom_max=zoom_max, shear_max=shear_max,
                         pixdim=MRSIChallengeDataModule.VOXEL_MM, allow_rot90=False,
                         interpolation=interpolation)
        unknown = set(kinds) - set(SPATIAL_KINDS) - {'rotation3d'}
        if unknown:
            raise ValueError(f"Unknown spatial transforms {sorted(unknown)}.")
        self.kinds = tuple(kinds)
        self.translation_mm = translation_mm
        self.field = field

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        out = super().process_tensor(data_array, water_array, backend, **kwargs)
        self.warp_field()
        return out

    def warp_field(self):
        """
        The B0 map and the brain mask through the warp just drawn, read linearly whatever the
        scan's interpolation: the map fills the field of view, where a Fourier series rings.
        """
        interpolation, self.interpolation = self.interpolation, 'linear'
        self.field.last_ = self.apply(self.field.last_[..., None],
                                      aug_spec_list=self.aug_specs_)[0][..., 0]
        self.field.mask_ = self.apply(self.field.mask_[..., None],
                                      aug_spec_list=self.aug_specs_)[0][..., 0]
        self.interpolation = interpolation

    def sample_augmentations(self, batch_size, pipeline='data', rng=None):
        specs = super().sample_augmentations(batch_size, pipeline=pipeline, rng=rng)
        on = lambda kind, spec, flag: kind in self.kinds and spec[flag]
        fov = [n * mm for n, mm in zip(MATRIX, MRSIChallengeDataModule.VOXEL_MM)]
        for s in specs:
            if not on('translation', s, 'do_translate'):
                s.update(do_translate=False, tx=0.0, ty=0.0, tz=0.0)
            elif self.translation_mm:       # the parent drew fractions of 1 (half the axis)
                s.update(tx=s['tx'] * 2 * self.translation_mm / fov[0],
                         ty=s['ty'] * 2 * self.translation_mm / fov[1],
                         tz=s['tz'] * 2 * self.translation_mm / fov[2])
            if not on('rotation', s, 'do_z_rot'):
                s.update(do_z_rot=False, z_angle_deg=0.0)
            if not on('rotation3d', s, 'do_random_csm_rot'):
                s.update(do_random_csm_rot=False, random_rot_deg=0.0)
            if not on('shear', s, 'do_shear'):
                s.update(do_shear=False, shear_xy=(0.0, 0.0), shear_z=0.0)
            flip = on('flip', s, 'do_flip')
            s.update(do_flip=flip, flip_x=flip, flip_y=False, flip_z=False)

            aniso, iso = on('anisotropic', s, 'do_anisotropic'), on('zoom', s, 'do_zoom')
            if not aniso:
                # the parent drew per axis when its anisotropic flag fired;
                # one axis of that draw is an isotropic draw from the same range
                s['zoom_xyz'] = (s['zoom_xyz'][0],) * 3 if iso else (1.0, 1.0, 1.0)
            s.update(do_anisotropic=aniso, do_zoom=iso and not aniso)

            s.update(do_rot90=False, k_rot90=0, do_coil_sub=False, coil_keep=None)
        return specs


#**************************************************************************************************#
#                                       Class ScanTransforms                                       #
#**************************************************************************************************#
#                                                                                                  #
# SpatialTransforms on the acquired scan: coil images combined, warped, back through the coils.    #
#                                                                                                  #
#**************************************************************************************************#
class ScanTransforms(SpatialTransforms):
    """
    SpatialTransforms on the acquired scan: coil images combined, warped, back through the coils.

    What augmentation can do to acquired data, whose noise moves with the head
    (MRAugment, Fabian et al. 2021): with --fixed-scans Augmentrum's transforms
    act here, on the fully sampled noisy scan before the acquisition undersamples
    it, instead of on the noise-free object. The coil-combined image is warped
    and goes back through the *coils*' unwarped maps.
    """

    def __init__(self, coils: CoilSampler, **kwargs):
        super().__init__(**kwargs)
        self.coils = coils

    def warp(self, v, specs):
        """*v* "(B, X, Y, Z, T, C)" coil-combined, warped by *specs*, back through the coils."""
        sense = self.coils.source.last_maps(v.device)[:, :, :, None, :]
        img = torch.sum(torch.conj(sense) * v, dim=-1)
        return self.apply(img, aug_spec_list=specs)[0][..., None] * sense

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        self.aug_specs_ = self.sample_augmentations(data_array.shape[0])
        self.warp_field()
        return self.warp(data_array, self.aug_specs_), water_array


#**************************************************************************************************#
#                                  Class ImageSpaceTransforms                                      #
#**************************************************************************************************#
#                                                                                                  #
# ScanTransforms on the reconstructed input and the acquisition's target alike, one draw.          #
#                                                                                                  #
#**************************************************************************************************#
class ImageSpaceTransforms(ScanTransforms):
    """
    ScanTransforms on the reconstructed input and the acquisition's target alike, one draw.

    Deep-ER augments in image space, after the reconstruction (Weiser et al.
    2025, 2.4): the aliasing turns with the head, where a warp of the object
    before the acquisition leaves it in place. The brain mask, read off the
    target, follows the warp.
    """

    def __init__(self, acquisition: 'Acquisition', coils: CoilSampler, **kwargs):
        super().__init__(coils, **kwargs)
        self.acquisition = acquisition

    def process_tensor(self, data_array, water_array=None, backend=None, **kwargs):
        self.aug_specs_ = self.sample_augmentations(data_array.shape[0])
        self.acquisition.last_target_ = self.warp(self.acquisition.last_target_, self.aug_specs_)
        self.warp_field()
        return self.warp(data_array, self.aug_specs_), water_array


#**************************************************************************************************#
#                                     Class CachedBirdcage                                         #
#**************************************************************************************************#
#                                                                                                  #
# Birdcage maps built once per grid; each call only applies its random turn.                       #
#                                                                                                  #
#**************************************************************************************************#
class CachedBirdcage(Birdcage):
    """
    Birdcage maps built once per grid; each call only applies its random turn.

    The parent's per-call turn is one phase added to every element, and its
    normalization only divides by the root-sum-of-squares, so the maps of a
    call are the unturned maps times exp(i * turn), drawn the same way. That
    saves rebuilding 32 coils over the whole grid in NumPy on every pull.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._unturned = {}
        self._on_device = {}
        self.last_key_, self.last_turn_ = None, 1.0

    def build(self, matrix, n_coils, rng):
        key = (tuple(matrix), n_coils)
        if key not in self._unturned:
            self._unturned[key] = super().build(matrix, n_coils, None)
        self.last_key_ = key
        self.last_turn_ = 1.0 if rng is None else np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
        return self._unturned[key] * np.complex64(self.last_turn_)

    def last_maps(self, device):
        """The maps of the last build on *device*: uploaded once, turned there."""
        key = self.last_key_ + (device,)
        if key not in self._on_device:
            self._on_device[key] = torch.as_tensor(self._unturned[self.last_key_], device=device)
        return self._on_device[key] * complex(self.last_turn_)


#**************************************************************************************************#
#                                         Class ScanCoils                                          #
#**************************************************************************************************#
#                                                                                                  #
# The receive array of the pull's subject: the birdcage's turn drawn once per subject.             #
#                                                                                                  #
#**************************************************************************************************#
class ScanCoils(CoilSampler):
    """The receive array of the pull's subject: the birdcage's turn drawn once per subject
    (--fixed-scans)."""

    def __init__(self, scans: FieldMap, **kwargs):
        super().__init__(**kwargs)
        self.scans = scans

    def maps_for(self, matrix):
        return self.source.maps(matrix, self.n_coils, scan_rng(self.scans, 2).numpy_rng())


#*************************#
#   domain transfer ops   #
#*************************#
_CHECKERBOARDS = {}


def checkerboard(shape, device, signed: bool = False):
    """
    The centered FFT without its shifts. For even sizes,
    fftshift(fftn(ifftshift(x))) = s * M * fftn(M * x) with M = (-1)^(x+y+z)
    and s = prod((-1)^(N/2)): a sign multiply instead of two full copies
    (torch's shifts are rolls). The same holds for the inverse. Returns M,
    or s * M when *signed* — which goes on exactly one side of the FFT.
    """
    key = (tuple(shape), device, signed)
    if key not in _CHECKERBOARDS:
        if any(n % 2 for n in shape):
            raise ValueError(f"checkerboard FFT needs even sizes, got {tuple(shape)}")
        grids = torch.meshgrid(*[torch.arange(n, device=device) for n in shape],
                               indexing='ij')
        board = (1 - 2 * (sum(grids) % 2)).to(torch.float32)
        if signed and sum(n // 2 for n in shape) % 2:
            board = -board
        _CHECKERBOARDS[key] = board
    return _CHECKERBOARDS[key]


def coil_first(sense):
    """
    "(X, Y, Z, C)" maps to the layout the transfers use: "(C, X, Y, Z, 2)",
    real and imaginary parts last, with the checkerboard folded in, so each
    transfer does one sign multiply.
    """
    sense = sense.permute(3, 0, 1, 2) * checkerboard(sense.shape[:3], sense.device)
    return torch.view_as_real(sense.contiguous())


def img_to_k(img, sense):
    """
    Coil-combined image channels to multi-coil k-space channels, batched.

    Both transfers do their arithmetic on real tensors and go complex only
    for the FFT itself: torch.compile generates nothing for complex tensors,
    but fuses everything on either side of the FFT into one kernel, in
    whatever layout the convolutions want.

    Args:
        img: "(B, 2, X, Y, Z)" real/imag channels.
        sense: "(C, X, Y, Z, 2)" maps from "coil_first", shared over the batch.

    Returns:
        "(B, 2C, X, Y, Z)" — real coils then imaginary coils, centered k-space.
    """
    re, im = img[:, 0, None], img[:, 1, None]                      # (B, 1, X, Y, Z)
    sr, si = sense[..., 0], sense[..., 1]                           # (C, X, Y, Z)
    coils = torch.stack((re * sr - im * si, re * si + im * sr), dim=-1)
    k = torch.fft.fftn(torch.view_as_complex(coils), dim=(-3, -2, -1))
    k = torch.view_as_real(k) * checkerboard(k.shape[-3:], k.device, signed=True)[..., None]
    return k.permute(0, 5, 1, 2, 3, 4).reshape(k.shape[0], -1, *k.shape[2:5])


def k_to_img(k, sense):
    """
    Multi-coil k-space channels to a coil-combined image, batched.

    The inverse companion of "img_to_k": inverse FFT per coil, then the
    conjugate-sensitivity combination.
    """
    n_coils, grid = k.shape[1] // 2, k.shape[-3:]
    kr = k.reshape(k.shape[0], 2, n_coils, *k.shape[2:]).permute(0, 2, 3, 4, 5, 1)
    # the 1/N of the inverse rides on the sign multiply, not a pass of its own
    kr = kr * (checkerboard(grid, k.device, signed=True) / grid.numel())[..., None]
    coils = torch.fft.ifftn(torch.view_as_complex(kr.contiguous()), dim=(-3, -2, -1),
                            norm='forward')
    cr, ci = torch.view_as_real(coils).unbind(-1)                  # (B, C, X, Y, Z)
    sr, si = sense[..., 0], sense[..., 1]
    return torch.stack(((cr * sr + ci * si).sum(dim=1),
                        (ci * sr - cr * si).sum(dim=1)), dim=1)    # (B, 2, X, Y, Z)


def piecewise_k_activation(x):
    """The paper's three-piece k-space nonlinearity: linear near zero, steeper tails."""
    return x + torch.relu((x - 1) / 2) + torch.relu((-1 - x) / 2)


#**************************************************************************************************#
#                                            Class Mix                                             #
#**************************************************************************************************#
class Mix(nn.Module):
    """Learnable convex combination of two same-shaped feature maps."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(1))

    def forward(self, a, b):
        w = torch.sigmoid(self.weight)
        return w * a + (1 - w) * b


#**************************************************************************************************#
#                                        Class InstanceNorm                                        #
#**************************************************************************************************#
#                                                                                                  #
# InstanceNorm3d without affine, as a plain reduction over the spatial axes.                       #
#                                                                                                  #
#**************************************************************************************************#
class InstanceNorm(nn.Module):
    """
    InstanceNorm3d without affine, as a plain reduction over the spatial axes.

    torch's instance_norm folds batch and channels into one axis, which
    copies a channels-last input to the contiguous layout first. Reduced in
    place, the norms keep the layer channels-last, where cuDNN convolves
    without transposing around every convolution. Statistics in float32.
    Only under torch.compile, which fuses the reduction: eager, torch's own
    kernel is faster.
    """

    def forward(self, x):
        if not torch.compiler.is_compiling():
            return nn.functional.instance_norm(x)
        x32 = x.to(torch.promote_types(x.dtype, torch.float32))
        var, mean = torch.var_mean(x32, dim=(2, 3, 4), correction=0, keepdim=True)
        return ((x32 - mean) * torch.rsqrt(var + 1e-5)).to(x.dtype)


#**************************************************************************************************#
#                                      Class InterlacerLayer                                       #
#**************************************************************************************************#
#                                                                                                  #
# One joint-domain layer: mix each branch with the other's domain transfer, then convolve.         #
#                                                                                                  #
#**************************************************************************************************#
class InterlacerLayer(nn.Module):
    """
    One joint-domain layer: mix each branch with the other's domain transfer,
    then convolve.

    Per the paper: the image branch runs three 3x3x3 conv blocks (2-64-2
    features), the k-space branch one block of 64 filters, which are the
    k-space channels themselves. A block is Deep-ER's: the norm, then the
    convolution, then the activation (ReLU in image space, three-piece in
    k-space), on every block, the last included. Each branch also sees the
    network inputs again, concatenated before the convolutions.

    Under autocast the convolutions run in reduced precision; their outputs
    come back in float32, so the domain transfers (FFTs) and the residual
    sums stay float32.
    """

    def __init__(self, n_coils: int, features: int = 64, channels_last: bool = False):
        super().__init__()
        k_ch = 2 * n_coils
        self.channels_last = channels_last

        self.mix_img = Mix()
        self.mix_k = Mix()

        self.img_convs = nn.Sequential(
            InstanceNorm(), nn.Conv3d(4, features, 3, padding='same'), nn.ReLU(),
            InstanceNorm(), nn.Conv3d(features, features, 3, padding='same'), nn.ReLU(),
            InstanceNorm(), nn.Conv3d(features, 2, 3, padding='same'), nn.ReLU(),
        )
        self.k_norm = InstanceNorm()
        self.k_conv = nn.Conv3d(2 * k_ch, k_ch, 3, padding='same')

    def forward(self, img_in, k_in, img0, k0, sense):
        img_mixed = self.mix_img(img_in, k_to_img(k_in, sense))
        k_mixed = self.mix_k(k_in, img_to_k(img_in, sense))

        layout = (torch.channels_last_3d if self.channels_last
                  else torch.contiguous_format)
        img_out = self.img_convs(
            torch.cat((img_mixed, img0), dim=1).contiguous(memory_format=layout))

        k_out = piecewise_k_activation(self.k_conv(self.k_norm(
            torch.cat((k_mixed, k0), dim=1).contiguous(memory_format=layout))))

        return img_out.float(), k_out.float()


#**************************************************************************************************#
#                                          Class DeepER                                            #
#**************************************************************************************************#
#                                                                                                  #
# Deep-ER: recurrent Interlacer layers with residual add-back and final 1x1x1 projections.         #
#                                                                                                  #
#**************************************************************************************************#
class DeepER(nn.Module):
    """
    Deep-ER: recurrent Interlacer layers with residual add-back and final
    1x1x1 projections, reconstructing one FID timepoint as a 3-D volume.

    Original implementation of Weiser et al. (NeuroImage 2025); batched over
    items and agnostic to the coil count.
    """

    def __init__(self, n_coils: int, n_layers: int = 10, features: int = 64,
                 channels_last: bool = False, from_kspace: bool = False):
        super().__init__()
        k_ch = 2 * n_coils
        self.from_kspace = from_kspace
        self.layers = nn.ModuleList(
            InterlacerLayer(n_coils, features, channels_last) for _ in range(n_layers))
        self.out_img = nn.Conv3d(4, 2, 1)
        self.out_k = nn.Conv3d(2 * k_ch, k_ch, 1)

    def forward(self, img0, k0, sense, batch=None):
        """sense: "(X, Y, Z, C)" complex maps, shared over the batch."""
        sense = coil_first(sense)
        img, k = img0, k0
        for layer in self.layers:
            img_delta, k_delta = layer(img, k, img0, k0, sense)
            img = img + img_delta
            k = k + k_delta
        img = self.out_img(torch.cat((img, img0), dim=1)).float()
        k = self.out_k(torch.cat((k, k0), dim=1)).float()
        if self.from_kspace:                # the paper's output: k-space, then the image
            img = k_to_img(k, sense)
        return img, k


#**********#
#   loss   #
#**********#
#: SSIM as torchmetrics defines it: a gaussian window of 11 points, sigma 1.5,
#: k1 0.01 and k2 0.03 on a data range of 1.
SSIM_WINDOW, SSIM_SIGMA, SSIM_C1, SSIM_C2 = 11, 1.5, 0.01 ** 2, 0.03 ** 2


def ssim(reco, target):
    """
    Per item, the mean SSIM over the volume (torchmetrics' definition,
    reflect-padded). The 3-D gaussian window is the product of three 1-D
    ones, so it is applied as three 11-tap convolutions: the 1331-tap one
    ran through a depthwise kernel whose backward alone took a tenth of the
    training step.
    """
    pad = SSIM_WINDOW // 2
    x = torch.cat((reco, target, reco * reco, target * target, reco * target))
    x = nn.functional.pad(x, (pad,) * 6, mode='reflect')
    taps = torch.arange(SSIM_WINDOW, device=x.device, dtype=x.dtype) - pad
    window = torch.exp(-(taps / SSIM_SIGMA) ** 2 / 2)
    window = window / window.sum()
    n_ch = x.shape[1]
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = SSIM_WINDOW
        x = nn.functional.conv3d(x, window.view(1, 1, *shape).expand(n_ch, 1, *shape),
                                 groups=n_ch)
    mu_r, mu_t, rr, tt, rt = x.split(reco.shape[0])
    var_r = (rr - mu_r ** 2).clamp(min=0.0)
    var_t = (tt - mu_t ** 2).clamp(min=0.0)
    cov = rt - mu_r * mu_t
    index = (((2 * mu_r * mu_t + SSIM_C1) * (2 * cov + SSIM_C2))
             / ((mu_r ** 2 + mu_t ** 2 + SSIM_C1) * (var_r + var_t + SSIM_C2)))
    return index.flatten(1).mean(dim=1)


def make_loss(use_ssim: bool = True):
    """
    The paper's image loss, MSE + (1 - SSIM), on brain-masked volumes.

    The volumes arrive on each timepoint's input scale (make_batch), the
    paper's normalisation. Deep-ER's code divides once more by the target's
    maximum, which its noise-free water data leaves at about the input's;
    with noise in the input alone that maximum falls far below the input's
    late in the FID, single timepoints reach losses of ~1e5 and the network
    learns to output nothing.
    """
    def loss_func(reco, target, mask):
        reco = reco * mask[:, None]
        target = target * mask[:, None]
        loss = nn.functional.mse_loss(reco, target)
        if use_ssim:
            loss = loss + (1 - ssim(reco, target).mean())
        return loss

    return loss_func


def metrics(reco, target, mask):
    """
    Per item, inside the brain mask and on the loss's scale: the error and
    target energies (for an NRMSE pooled over a subject's timepoints) and SSIM.

    NRMSE is pooled, not averaged per timepoint: late in the FID the target
    is nearly zero, so a per-timepoint ratio runs into the thousands and
    would decide the mean on its own.
    """
    m = mask[:, None]
    err = (((reco - target) * m) ** 2).sum(dim=(1, 2, 3, 4))
    energy = ((target * m) ** 2).sum(dim=(1, 2, 3, 4))
    return err, energy, ssim(reco * m, target * m)


#**********#
#   data   #
#**********#
#: What make_batch scales a pull's volumes by: each timepoint's own input maximum ('timepoint',
#: Deep-ER's normalisation, which lifts the noise-only tail of the FID to the signal's level) or
#: the pull's ('pull': the tail stays small, and the loss is decided where the signal is).
SCALE = 'timepoint'


def make_batch(x, y, sense, b0, truth=None, acq=None):
    """
    One pull, "(X, Y, Z, n, C)" complex input and target over its kept
    timepoints, into a batch of n per-timepoint volumes: the coil-combined
    image, the multi-coil k-space and the target image, each timepoint
    scaled by the maximum of its input image magnitude (Deep-ER's
    normalisation); the noise-free *truth* of the fixed sets alike. Every
    coil-combined image has its B0 undone by *b0* ("FieldMap.phasor"), as
    Deep-ER's pipeline does before the network; *b0* rides along, and so
    does the acquisition's operator (*acq*, its "last_acquisition_") as
    'acq_coords', 'acq_dcf' and 'acq_gain', for a model that applies the
    acquisition to its own iterates.

    The simulated metabolite signal is exactly zero outside the head, so the
    brain mask falls out of the (augmented) target itself and stays
    consistent with any spatial warp. The input is masked with it, as
    Deep-ER masks its input, and its k-space is Deep-ER's: the masked
    coil-combined image through the coils.
    """
    ys = y.permute(3, 0, 1, 2, 4)                                  # (n, X, Y, Z, C)
    mask = (ys.abs().sum(dim=(0, 4)) > 0).float()                  # (X, Y, Z)
    xs = x.permute(3, 0, 1, 2, 4)
    combine = lambda v: torch.sum(torch.conj(sense) * v, dim=-1) * b0  # (n, X, Y, Z)
    as_channels = lambda c: torch.stack((c.real, c.imag), dim=1)   # (n, 2, X, Y, Z)

    img = combine(xs) * mask
    scale = img.abs().flatten(1).amax(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1, 1)
    if SCALE == 'pull':
        scale = scale.amax().expand_as(scale)

    batch = {
        'inputs_img':    as_channels(img) / scale,
        'inputs_kspace': kspace_input(img, sense) / scale,
        'img_gt':        as_channels(combine(ys)) / scale,
        'mask':          mask.expand(xs.shape[0], -1, -1, -1).contiguous(),
        'sense':         sense,
        'scale':         scale,
        'b0':            b0,
    }
    if truth is not None:
        batch['img_truth'] = as_channels(combine(truth.permute(3, 0, 1, 2, 4))) / scale
    if acq is not None:
        batch.update(acq_coords=torch.as_tensor(acq['coords'], device=img.device),
                     acq_dcf=torch.as_tensor(acq['dcf'], device=img.device).to(torch.cfloat),
                     acq_gain=torch.as_tensor(acq['gain'], device=img.device).float())
    return batch


#: Batch entries shared by all its timepoints, not sliced with them.
SHARED = ('sense', 'acq_coords', 'acq_dcf', 'acq_gain')


def kspace_input(img, sense):
    """Deep-ER's k-space input: coil-combined images (n, X, Y, Z) through the coils, as real and
    imaginary channels (n, 2C, X, Y, Z)."""
    grid, dev = img.shape[1:4], img.device                         # centered FFT, see checkerboard
    coils = img[..., None] * sense                                 # (n, X, Y, Z, C)
    k = torch.fft.fftn(coils.permute(0, 4, 1, 2, 3) * checkerboard(grid, dev), dim=(-3, -2, -1))
    k = k * checkerboard(grid, dev, signed=True)                   # (n, C, X, Y, Z)
    return torch.cat((k.real, k.imag), dim=1)


def pulls(aug, split: str, device):
    """Yield (batch, timepoints) per pull of a split, on the device."""
    pipe = aug.pipelines[split]
    coil = next(s for s in pipe.steps if isinstance(s, CoilSampler))
    sampler = next(s for s in pipe.steps if isinstance(s, TimepointSampler))
    acquisition = next(s for s in pipe.steps if isinstance(s, Acquisition))
    field = next(s for s in pipe.steps if isinstance(s, FieldMap))
    for x, *truth in aug.dataloader(split=split, framework='pytorch'):
        sense = coil.source.last_maps(device)
        x = x[0].to(device, torch.cfloat)                          # (X, Y, Z, n, C)
        y = acquisition.last_target_[0].to(device, torch.cfloat)
        truth = truth[0][0].to(device, torch.cfloat) if truth else None
        b0 = field.phasor(sampler.last_timepoints_, device)
        yield (make_batch(x, y, sense, b0, truth, acquisition.last_acquisition_),
               sampler.last_timepoints_)


def build_train_data(args, device):
    """The training subjects wrapped in Augmentrum, one volume per pull."""
    args.pool_on_gpu = pool_on_gpu(args, device)       # decided once, before the pool is loaded
    return MRSIChallengeData(
        args.data_dir, signal='clean',
        splits={'train': subjects(args)['train']},
        batch_size=1,                      # one volume per pull; batching is over timepoints
        pipelines={'train': build_pipeline(args, device)},
        outputs={'train': ('data',)},
        modes={'train': 'on-the-fly'},
        backend='pytorch', volatile=True, seed=args.seed,
        # the whole pool on the GPU skips the copy per pull
        device=device if args.pool_on_gpu else None,
    )


def pool_on_gpu(args, device) -> bool:
    """--pool-on-gpu, or by default: on when the GPU has room for it and 16 GB more."""
    if device.type != 'cuda':
        return False
    if args.pool_on_gpu is not None:
        return args.pool_on_gpu
    free, _ = torch.cuda.mem_get_info(device)
    return free > args.train * POOL_GB_PER_SUBJECT * 1e9 + 16e9


def subjects(args):
    """
    *args.train* contest subjects drawn by *args.seed* for training and the last *args.val* for
    validation, whatever the training size: Sub1-19 and Sub20-24 at the defaults.
    """
    contest = MRSIChallengeDataModule.TRAIN_SUBJECTS
    pool, val = contest[:-args.val], contest[-args.val:]
    train = np.random.default_rng(args.seed).choice(len(pool), args.train, replace=False)
    return MRSIChallengeDataModule.resolve({'train': [pool[i] for i in sorted(train)], 'val': val})


def fixed_set(args, device, split: str, names, acc: float, n_timepoints: int):
    """
    The fixed inputs of a validation or test split, one pull per subject.

    Built from EVALUATION's root seed, so every run — whatever its own seed
    or condition — sees the same coils, masks, noise and timepoints. The
    validation subjects ship only the metabolites, so they get the challenge's
    macromolecules and baseline (ChallengeMM, ChallengeBaseline); the test truth
    ('meta+mm+baseline') has its own.
    """
    is_test = split.startswith('test')
    signal = 'meta+mm+baseline' if is_test else 'clean'
    field = FieldMap(args.data_dir, names, signal)
    aug = MRSIChallengeData(
        args.data_dir, signal={split: signal},
        splits={split: tuple(names)},
        batch_size=1,
        pipelines={split: eval_pipeline(args, device, field, n_timepoints, acc,
                                        add_mm=not is_test)},
        outputs={split: ('data', 'truth')},
        modes={split: 'fixed'},
        backend='pytorch', volatile=True, seed=EVALUATION['seed'],
    )
    return aug, split


#**************#
#   batching   #
#**************#
class Prefetcher:
    """
    Builds the next batches in a background thread, on its own CUDA stream,
    while the current one trains. The pipeline runs almost entirely in torch
    kernels, which release the GIL, so the two overlap.
    """

    def __init__(self, make_iter, device, depth: int = 2):
        self.queue = queue.Queue(maxsize=depth)
        self.cuda = device.type == 'cuda'
        self.stream = torch.cuda.Stream(device) if self.cuda else None
        self.stopped = False
        self.thread = threading.Thread(target=self._run, args=(make_iter,), daemon=True)
        self.thread.start()

    def _run(self, make_iter):
        try:
            if self.cuda:
                torch.cuda.set_device(self.stream.device)
                with torch.cuda.stream(self.stream):
                    for item in make_iter():
                        if self.stopped:
                            return
                        self.stream.synchronize()
                        self.queue.put(item)
            else:
                for item in make_iter():
                    if self.stopped:
                        return
                    self.queue.put(item)
        except BaseException as error:              # surfaced in the training thread
            self.queue.put(error)

    def close(self):
        """
        Stops the thread after the batch it is building. Left running, it can
        be inside torch when the interpreter exits, which then aborts
        ("terminate called without an active exception") after the run is done.
        """
        self.stopped = True
        while self.thread.is_alive():
            try:
                self.queue.get(timeout=0.1)
            except queue.Empty:
                pass

    def __iter__(self):
        return self

    def __next__(self):
        item = self.queue.get()
        if isinstance(item, BaseException):
            raise item
        batch, timepoints = item
        if self.cuda:
            # made on the side stream, used and freed on this one
            for value in batch.values():
                value.record_stream(torch.cuda.current_stream())
        return batch, timepoints


#*************#
#   preview   #
#*************#
def preview(args):
    """
    Render the configured pipeline on subject 0 for hand-tuning: raw vs
    target vs input images, the trajectory's kept/dropped shots, the k-space
    mask, centre-voxel spectra and NAA-band metabolite maps. Saved to
    <out-dir>/preview_<run name>.png. Runs on the CPU over the whole FID.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from augmentrum.core import NIfTI_MRS_Plus
    from augmentrum.sampling.kspace_sampling import (ShotUndersampler,
                                                     TrajectoryRegistry)

    # One deterministic subject through the exact training chain.
    aug = MRSIChallengeData(
        args.data_dir, signal='clean', splits={'train': subjects(args)['train'][:1]},
        batch_size=1, pipelines={'train': build_pipeline(args, 'cpu', keep_all=True)},
        outputs={'train': ('data',)}, modes={'train': 'on-the-fly'},
        backend='pytorch', volatile=True, seed=args.seed,
    )
    data, _ = aug.splits['train']
    subject = data.nifti_list[0]
    plus = NIfTI_MRS_Plus(nifti_list=[subject], backend=Backend.PYTORCH,
                          volatile=True)
    pipe = aug.pipelines['train']
    batch_params = pipe.sample_batch_parameters(1)
    print("drawn augmentation parameters for this preview:")
    for step_idx, params in batch_params.items():
        name = pipe.steps[step_idx].__class__.__name__
        values = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in params.items())
        print(f"  {name}: {values}")
    out, _, taps = pipe(plus, None, batch_params=batch_params)
    spatial = next((s for s in pipe.steps if isinstance(s, SpatialTransforms)), None)
    if spatial is not None:
        print(f"  SpatialTransforms {spatial.kinds}: {spatial.aug_specs_[0]}")

    x = out.get_data(Backend.PYTORCH)[0].to(torch.cfloat)         # (X, Y, Z, T, C)
    y = next(s for s in pipe.steps if isinstance(s, Acquisition)).last_target_[0].to(torch.cfloat)
    raw = torch.as_tensor(np.asarray(subject[:]), dtype=torch.cfloat)  # (X, Y, Z, T)

    coil = next(s for s in pipe.steps if isinstance(s, CoilSampler))
    sense = torch.as_tensor(coil.last_maps_, dtype=torch.cfloat)
    cc = lambda vol: torch.sum(torch.conj(sense)[:, :, :, None, :] * vol, dim=-1)
    x_cc, y_cc = cc(x), cc(y)                                     # (X, Y, Z, T)

    sw = 1.0 / subject.dwelltime
    sf = subject.spectrometer_frequency[0]

    def spectra(vol):
        spec = torch.fft.fftshift(torch.fft.ifft(vol, dim=-1), dim=-1)
        freq = np.fft.fftshift(np.fft.fftfreq(vol.shape[-1], d=1.0 / sw))
        return spec, 4.7 - freq / sf

    def naa_map(vol):
        return band_map(vol, sw, sf, MAP_BANDS['NAA'])

    z_mid = x.shape[2] // 2
    vx, vy = x.shape[0] // 2, x.shape[1] // 2
    ink, kept_col, drop_col = '#374151', '#2563eb', '#d1d5db'
    in_col, gt_col, raw_col = '#d97706', '#2563eb', '#9ca3af'

    fig, axes = plt.subplots(3, 3, figsize=(14, 13))

    # row 1: images at t=0
    vmax = y_cc[:, :, z_mid, 0].abs().max()
    for ax, img, label in [
            (axes[0, 0], raw[:, :, z_mid, 0].abs(), 'raw challenge |image| (unaugmented)'),
            (axes[0, 1], y_cc[:, :, z_mid, 0].abs(), 'target |image| (augmented, tapped)'),
            (axes[0, 2], x_cc[:, :, z_mid, 0].abs(), 'input |image| (undersampled + noise)')]:
        scale = raw[:, :, z_mid, 0].abs().max() if 'raw' in label else vmax
        ax.imshow(img.numpy().T, cmap='gray', origin='lower', vmax=float(scale))
        ax.set_xlabel(label, color=ink)
        ax.set_xticks([]), ax.set_yticks([])

    # row 2: trajectory shots, k-space mask, centre-voxel spectra
    ax = axes[1, 0]
    traj_cfg = TRAJECTORIES[args.trajectory]
    if 'trajectory' in traj_cfg:
        matrix = tuple(int(n) for n in x.shape[:3])
        voxel = MRSIChallengeDataModule.VOXEL_MM
        geom = {"matrix": matrix, "ndim": 3, "inferred": [],
                "fov_mm": tuple(v * n for v, n in zip(voxel, matrix))}
        params = {**traj_cfg.get('traj_params', {}), 'seed': args.seed}
        shots, meta = TrajectoryRegistry.create(
            traj_cfg['trajectory'], **params).generate(geom)
        kept, _ = ShotUndersampler.undersample_shots(
            shots, traj_cfg['undersampling'], (args.acc_low + args.acc_high) / 2,
            {'seed': args.seed}, trajectory_name=traj_cfg['trajectory'])
        kept = np.asarray(kept).astype(bool)
        # For stacks: the first kz partition. For true 3-D readouts there is
        # no partition — draw the in-plane projection of a legible subset.
        n_show = int(meta.get('n_inplane_shots', min(len(shots), 150)))
        for i in range(n_show):
            pts = np.asarray(shots[i])
            ax.plot(pts[:, 0], pts[:, 1], lw=0.6,
                    color=kept_col if kept[i] else drop_col,
                    alpha=0.8 if kept[i] else 0.5)
        where = ('first kz partition' if 'n_inplane_shots' in meta
                 else f'kx-ky projection, first {n_show} shots')
        ax.set_xlabel(f"{args.trajectory}: kept (blue) vs dropped shots,\n{where}",
                      color=ink, fontsize=9)
        ax.set_aspect('equal')
    else:
        ax.text(0.5, 0.5, 'Cartesian:\nphase-encoded grid,\nsee mask →',
                ha='center', va='center', color=ink, transform=ax.transAxes)
    ax.set_xticks([]), ax.set_yticks([])

    # Full 3-D FFT so per-partition structure is not unioned away, then the
    # SAME view for every trajectory — sampling density averaged over kz,
    # fixed [0, 1] scale — so the four trajectory previews are comparable.
    k3 = torch.fft.fftshift(torch.fft.fftn(x[..., 0, 0], dim=(0, 1, 2)),
                            dim=(0, 1, 2)).abs().numpy()
    covered = (k3 > 1e-6 * k3.max())
    axes[1, 1].imshow(covered.mean(axis=2).T, cmap='gray', origin='lower',
                      vmin=0.0, vmax=1.0)
    axes[1, 1].set_xlabel(f"sampling density, mean over kz — "
                          f"{covered.mean():.0%} of 3-D bins", color=ink)
    axes[1, 1].set_xticks([]), axes[1, 1].set_yticks([])

    ax = axes[1, 2]
    s_raw, ppm = spectra(raw[vx, vy, z_mid])
    s_gt, _ = spectra(y_cc[vx, vy, z_mid])
    s_in, _ = spectra(x_cc[vx, vy, z_mid])
    ax.plot(ppm, s_raw.abs().numpy(), color=raw_col, lw=1.0, label='raw (clean sim)')
    ax.plot(ppm, s_gt.abs().numpy(), color=gt_col, lw=1.2, label='target')
    ax.plot(ppm, s_in.abs().numpy(), color=in_col, lw=0.9, alpha=0.85, label='input')
    ax.set_xlim(4.5, 0.5)
    ax.set_xlabel('ppm', color=ink)
    ax.set_ylabel('|spectrum| (a.u.)', color=ink)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.15)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    # row 3: NAA-band (1.8-2.2 ppm) metabolite maps
    maps = [(naa_map(raw), 'NAA-band map, raw'),
            (naa_map(y_cc), 'NAA-band map, target'),
            (naa_map(x_cc), 'NAA-band map, input')]
    vmax_map = float(maps[1][0][:, :, z_mid].max())
    for ax, (mmap, label) in zip(axes[2], maps):
        ax.imshow(mmap[:, :, z_mid].numpy().T, cmap='magma', origin='lower',
                  vmax=vmax_map)
        ax.set_xlabel(label, color=ink)
        ax.set_xticks([]), ax.set_yticks([])

    fig.tight_layout()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"preview_{run_name(args)}.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


#**************#
#   training   #
#**************#
def run_name(args) -> str:
    return (f"{args.arm}_{args.spatial}{'_paul' if args.paul else ''}{'_swap' if args.swap else ''}"
            f"{'_noise' if args.noise else ''}{'_fixed' if args.fixed_scans else ''}"
            f"{'_sinc' if args.interpolation == 'sinc' else ''}"
            f"_{args.trajectory}_n{args.train}_s{args.seed}")


def run_batch(model, loss_func, batch, amp: bool):
    """One forward pass + loss on a batch."""
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        reco_img, _ = model(batch['inputs_img'], batch['inputs_kspace'], batch['sense'], batch)
    return loss_func(reco_img, batch['img_gt'], batch['mask']), reco_img


#: Timepoints the model sees at once when evaluating; a test subject has 32.
EVAL_CHUNK = 8


@torch.no_grad()
def evaluate(model, loss_func, batches, amp: bool):
    """Mean loss, NRMSE and SSIM over fixed batches, and the same per batch."""
    model.eval()
    rows = []
    for batch in batches:
        n = batch['inputs_img'].shape[0]
        losses, errs, energies, ssims = [], [], [], []
        for lo in range(0, n, EVAL_CHUNK):
            part = {k: (v if k in SHARED else v[lo:lo + EVAL_CHUNK]) for k, v in batch.items()}
            loss, reco = run_batch(model, loss_func, part, amp)
            err, energy, ssim = metrics(reco, part['img_gt'], part['mask'])
            losses.append(loss.item() * len(err))
            errs.append(err)
            energies.append(energy)
            ssims.append(ssim)
        nrmse = (torch.cat(errs).sum() / torch.cat(energies).sum().clamp(min=1e-12)).sqrt()
        rows.append({'loss': sum(losses) / n, 'nrmse': nrmse.item(),
                     'ssim': torch.cat(ssims).mean().item()})
    model.train()
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}, rows


def load_val_maps(args, device, names, pull: int = 48):
    """
    What the validation scores need of every subject: its whole FID's inputs at the validation
    acceleration (bf16, with their scales) and coils, the band maps (MAP_BANDS, B0 undone) of the
    truth and of the target in its brain, and the truth's LCModel concentrations on
    LCMODEL_VAL_VOXELS voxels of its middle slice, on the CPU. The FID goes through the fixed
    chain *pull* timepoints at a time; the fixed seed gives every pull the same coils and
    trajectory.
    """
    out = []
    for name in names:
        imgs, scales, truths, targets, lo, n_total = [], [], [], [], 0, None
        while n_total is None or lo < n_total:
            timepoints = range(lo, lo + pull if n_total is None else min(lo + pull, n_total))
            aug, split = fixed_set(args, device, 'val', [name], EVALUATION['val_acc'], timepoints)
            nii = aug.splits[split][0].nifti_list[0]
            n_total, sw, sf = nii.shape[3], 1.0 / nii.dwelltime, nii.spectrometer_frequency[0]
            field = next(s for s in aug.pipelines[split].steps if isinstance(s, FieldMap))
            batch, _ = next(pulls(aug, split, device))
            if SCALE == 'pull' and scales:        # the whole FID on its first pull's scale
                first = scales[0][:1].to(device)
                for key in ('inputs_img', 'inputs_kspace', 'img_gt', 'img_truth'):
                    batch[key] = batch[key] * (batch['scale'] / first)
                batch['scale'] = first.expand_as(batch['scale'])
            imgs.append(batch['inputs_img'].to('cpu', torch.bfloat16))
            scales.append(batch['scale'].cpu())
            for key, store in (('img_truth', truths), ('img_gt', targets)):
                store.append((torch.complex(batch[key][:, 0], batch[key][:, 1])
                              * batch['scale'][:, 0]).cpu())
            lo += len(timepoints)
        truth, target = (torch.cat(v).permute(1, 2, 3, 0) for v in (truths, targets))
        mask = brain_mask(truth, sw, sf)
        fit = lcmodel_val_voxels(mask)
        out.append({'img': torch.cat(imgs), 'scale': torch.cat(scales),
                    'sense': batch['sense'].cpu(), 'mask': mask, 'fit': fit,
                    'acq': {k: batch[k].cpu() for k in batch if k.startswith('acq_')},
                    'b0map': field.last_[0].float().cpu(), 't': field.t.cpu(),
                    'maps': {met: band_map(truth, sw, sf, band) for met, band in MAP_BANDS.items()},
                    'maps_target': {met: band_map(target, sw, sf, band)
                                    for met, band in MAP_BANDS.items()},
                    'lcmodel': lcmodel_maps(truth, mask.cpu(), sw, sf, args.data_dir, fit=fit),
                    'sw': sw, 'sf': sf, 'data_dir': args.data_dir})
    return out


def lcmodel_val_voxels(mask):
    """LCMODEL_VAL_VOXELS voxels spread evenly over the brain's middle slice, as a mask."""
    fit = mask.cpu().clone()
    fit[..., torch.arange(fit.shape[2]) != fit.shape[2] // 2] = False
    where = fit.nonzero()
    keep = where[torch.linspace(0, len(where) - 1, min(LCMODEL_VAL_VOXELS, len(where))).round().long()]
    fit = torch.zeros_like(fit)
    fit[keep[:, 0], keep[:, 1], keep[:, 2]] = True
    return fit


@torch.no_grad()
def map_score(model, val_maps, device, amp: bool) -> dict:
    """
    The validation scores, each the NRMSE of the reconstruction's maps, the mean over MAP_BANDS
    and subjects: 'maps' the band maps against the truth's in the brain (the pipeline's own
    resolution loss sets its floor), 'maps_target' against the fully sampled target's (what the
    undersampling alone costs), 'lcmodel' the LCModel concentrations on the middle slice's
    LCMODEL_VAL_VOXELS against the truth's fit. The maps are what the reconstruction is for; the
    loss weighs every timepoint alike, and late in the FID there is only noise. No *model*
    scores the input itself.
    """
    model = model.eval() if model is not None else (lambda img, k, sense, batch: (img, None))
    scores = {'maps': [], 'maps_target': [], 'lcmodel': []}
    for s in val_maps:
        sense, recos = s['sense'].to(device), []
        shared = {k: v.to(device) for k, v in s['acq'].items()}
        b0map = s['b0map'].to(device).double()
        for lo in range(0, len(s['img']), EVAL_CHUNK):
            img = s['img'][lo:lo + EVAL_CHUNK].to(device, torch.float32)
            angle = -2.0 * np.pi * s['t'][lo:lo + EVAL_CHUNK].to(device).double().view(-1, 1, 1, 1) * b0map
            batch = dict(shared, b0=torch.polar(torch.ones_like(angle), angle).to(torch.cfloat))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                reco, _ = model(img, kspace_input(torch.complex(img[:, 0], img[:, 1]), sense),
                                sense, batch)
            recos.append(torch.complex(reco[:, 0].float(), reco[:, 1].float())
                         * s['scale'][lo:lo + EVAL_CHUNK, 0].to(device))
        fid, mask = torch.cat(recos).permute(1, 2, 3, 0), s['mask'].to(device)
        nrmse = lambda a, b, m: float((a - b)[m].norm() / b[m].norm())
        for met, band in MAP_BANDS.items():
            out = band_map(fid, s['sw'], s['sf'], band)
            scores['maps'].append(nrmse(out, s['maps'][met].to(device), mask))
            scores['maps_target'].append(nrmse(out, s['maps_target'][met].to(device), mask))
        fitted = lcmodel_maps(fid.cpu(), s['mask'], s['sw'], s['sf'], s['data_dir'], fit=s['fit'])
        for met in MAP_BANDS:
            scores['lcmodel'].append(nrmse(fitted[met], s['lcmodel'][met], s['fit']))
    if isinstance(model, nn.Module):
        model.train()
    return {key: float(np.mean(v)) for key, v in scores.items()}


def scores_line(scores: dict) -> str:
    return (f"maps {scores['maps']:.4f}  maps/target {scores['maps_target']:.4f}  "
            f"lcmodel {scores['lcmodel']:.4f}")


def load_fixed(args, device, split, names, acc, n_timepoints, keep_on):
    """Every pull of a fixed split, as batches on *keep_on*."""
    aug, split = fixed_set(args, device, split, names, acc, n_timepoints)
    out = []
    for batch, _ in pulls(aug, split, device):
        out.append({k: v.to(keep_on) for k, v in batch.items()})
    return out


def to_device(batches, device):
    for batch in batches:
        yield {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def test(args, model, loss_func, device, amp):
    """Every test subject at every test acceleration, per subject."""
    results = {}
    for acc in EVALUATION['test_acc']:
        for track in args.test:
            split = f'test_{track}'
            names = getattr(MRSIChallengeDataModule, f'{track.upper()}_SUBJECTS')
            aug, split = fixed_set(args, device, split, names, acc,
                                   EVALUATION['test_timepoints'])
            batches = (batch for batch, _ in pulls(aug, split, device))
            mean, rows = evaluate(model, loss_func, batches, amp)
            results[f'acc{acc:g}/{track}'] = {'mean': mean,
                                              'subjects': dict(zip(names, rows))}
            print(f"  test acc {acc:g} {track}: loss {mean['loss']:.4f}  "
                  f"nrmse {mean['nrmse']:.4f}  ssim {mean['ssim']:.4f}")
    return results


def train(args):
    device = torch.device(args.device if args.device else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = args.amp and device.type == 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if args.preview:
        preview(args)
        return

    aug = build_train_data(args, device)
    model = DeepER(n_coils=args.n_coils, n_layers=args.n_layers,
                   channels_last=args.channels_last,
                   from_kspace=args.output == 'kspace').to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last_3d)
    loss_func = make_loss()
    step_model = torch.compile(model) if args.compile else model

    if args.dry_run:
        batch, timepoints = next(pulls(aug, 'train', device))
        print(f"  timepoints     {sorted(int(t) for t in timepoints)}")
        for key, value in batch.items():
            print(f"  {key:14s} {tuple(value.shape)!s:24s} {value.dtype}")
        loss, reco = run_batch(step_model, loss_func, batch, amp)
        loss.backward()
        grads = sum(p.grad.abs().sum().item() for p in model.parameters()
                    if p.grad is not None)
        print(f"  reco_img       {tuple(reco.shape)}")
        print(f"  loss           {loss.item():.6f}   (grad magnitude {grads:.3g})")
        print("Dry run OK — data, model, loss and gradients are wired.")
        return

    if args.bench:
        bench(args, aug, step_model, loss_func, device, amp)
        return

    out_dir = Path(args.out_dir) / run_name(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(
        {'args': vars(args), 'spatial': SPATIAL, 'paul': PAUL, 'ranges': RANGES,
         'evaluation': EVALUATION}, indent=2, default=str))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 fused=device.type == 'cuda')
    step, best_maps = 0, float('inf')
    last_path = out_dir / 'last.pt'
    log_path = out_dir / 'log.csv'
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, best_maps = state['step'], state['best_maps']
        # a fresh stream, so the resumed run does not replay its first batches
        aug.reseed(args.seed + step)
        print(f"resumed at step {step}")
    else:
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['step', 'train_loss', 'val_loss', 'val_nrmse',
                                    'val_ssim', 'val_maps', 'val_maps_target', 'val_lcmodel', 'ms_per_step'])

    val_names = subjects(args)['val']
    val_set = load_fixed(args, device, 'val', val_names, EVALUATION['val_acc'],
                         EVALUATION['val_timepoints'],
                         keep_on='cpu' if args.val_on_cpu else device)
    val_maps = load_val_maps(args, device, val_names)
    print(f"validation: {len(val_set)} subjects x {EVALUATION['val_timepoints']} "
          f"timepoints at acceleration {EVALUATION['val_acc']:g}, and their maps (the input's "
          f"{scores_line(map_score(None, val_maps, device, amp))})")

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                         group=Path(args.out_dir).name, name=run_name(args),
                         config=vars(args), resume='allow',
                         id=f"{Path(args.out_dir).name}-{run_name(args)}")

    batches = Prefetcher(lambda: pulls(aug, 'train', device), device, args.prefetch)
    model.train()
    running, t0 = [], time.time()
    while step < args.steps:
        batch, _ = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = run_batch(step_model, loss_func, batch, amp)
        loss.backward()
        optimizer.step()
        running.append(loss.detach())
        step += 1

        if step % args.eval_every and step != args.steps:
            continue
        ms = (time.time() - t0) / len(running) * 1e3
        train_loss = torch.stack(running).mean().item()
        val, _ = evaluate(step_model, loss_func, to_device(val_set, device), amp)
        scores = map_score(step_model, val_maps, device, amp)
        print(f"step {step:7d}/{args.steps}  train {train_loss:.5f}  val {val['loss']:.5f}  "
              f"nrmse {val['nrmse']:.4f}  ssim {val['ssim']:.4f}  {scores_line(scores)}  "
              f"({ms:.0f} ms/step)", flush=True)
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([step, train_loss, val['loss'], val['nrmse'], val['ssim'],
                                    *scores.values(), round(ms, 1)])
        if run:
            run.log({'loss/train': train_loss, 'loss/val': val['loss'],
                     'val/nrmse': val['nrmse'], 'val/ssim': val['ssim'],
                     **{f'val/{k}': v for k, v in scores.items()}, 'ms_per_step': ms}, step=step)
        if scores['lcmodel'] < best_maps:     # the checkpoint whose concentrations are best
            best_maps = scores['lcmodel']
            torch.save(model.state_dict(), out_dir / 'best.pt')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'step': step, 'best_maps': best_maps}, last_path)
        running, t0 = [], time.time()

    batches.close()
    del batches, val_set, val_maps
    results = {}
    for weights in ('last', 'best'):
        if weights == 'best':
            model.load_state_dict(torch.load(out_dir / 'best.pt', map_location=device))
        print(f"test, {weights} weights:")
        results[weights] = test(args, model, loss_func, device, amp)
    (out_dir / 'test.json').write_text(json.dumps(results, indent=2))
    if run:
        run.summary.update({f'test/{w}/{k}/{m}': v['mean'][m]
                            for w, r in results.items() for k, v in r.items()
                            for m in v['mean']})
        run.finish()
    print(f"Done. Checkpoints, logs and test.json in {out_dir}")


def bench(args, aug, model, loss_func, device, amp):
    """Time data only, model only, and the full prefetched step."""
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    gen = pulls(aug, 'train', device)
    batch, _ = next(gen)
    sync()
    t0 = time.time()
    for _ in range(args.bench):
        next(gen)
    sync()
    data_ms = (time.time() - t0) / args.bench * 1e3

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 fused=device.type == 'cuda')

    def step(b):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = run_batch(model, loss_func, b, amp)
        loss.backward()
        optimizer.step()

    for _ in range(3):                             # warm-up (and compile)
        step(batch)
    sync()
    t0 = time.time()
    for _ in range(args.bench):
        step(batch)
    sync()
    model_ms = (time.time() - t0) / args.bench * 1e3

    batches = Prefetcher(lambda: pulls(aug, 'train', device), device, args.prefetch)
    step(next(batches)[0])
    sync()
    t0 = time.time()
    for _ in range(args.bench):
        step(next(batches)[0])
    sync()
    full_ms = (time.time() - t0) / args.bench * 1e3
    batches.close()
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0
    print(f"data {data_ms:.0f} ms/pull   model {model_ms:.0f} ms/step   "
          f"prefetched step {full_ms:.0f} ms   peak GPU {peak:.1f} GB   "
          f"pool on {'GPU' if args.pool_on_gpu else 'CPU'}")


#************#
#   ablation   #
#************#
def conditions():
    """(arm, spatial, noise) of every ablation run: each arm alone, with each
    spatial transform, with all of them, with extra noise, with all plus noise."""
    extras = ([(s, False) for s in ('none',) + SPATIAL_KINDS + ('all',)]
              + [('none', True), ('all', True)])
    return [(arm, spatial, noise) for arm in ARMS for spatial, noise in extras]


def condition_argv(arm, spatial, noise):
    return ['--arm', arm, '--spatial', spatial] + (['--noise'] if noise else [])


#: Options that pick a run or drive the grid; everything else is passed on.
GRID_OWN = {'arm', 'spatial', 'noise', 'seed', 'device', 'gpus', 'per_gpu',
            'seeds', 'stagger', 'tune', 'fetch', 'resume', 'bench', 'dry_run', 'preview',
            'figures'}


def passed_on(parser, args):
    """The command-line options of *args* that differ from their defaults."""
    argv = []
    for action in parser._actions:
        dest = action.dest
        if dest in GRID_OWN or not action.option_strings or dest == 'help':
            continue
        value = getattr(args, dest)
        if value == action.default:
            continue
        flag = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            argv.append(flag if value else f"--no-{flag[2:]}")
        elif isinstance(action, argparse._StoreTrueAction):
            argv.append(flag)
        elif isinstance(value, (list, tuple)):
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    return argv


def fetch_all(args):
    """Every subject the ablation touches, downloaded once before any run starts."""
    M = MRSIChallengeDataModule
    names = list(M.TRAIN_SUBJECTS) + list(M.TRACK1_SUBJECTS) + list(M.TRACK2_SUBJECTS)
    M.fetch(names, root=args.data_dir)
    print(f"all {len(names)} subjects in {args.data_dir}")


def challenge_mm(args):
    """
    The challenge's macromolecules of every contest subject into MM_DIR, once: the two strongest
    spectral shapes of the training subjects' xtAll - xtMeta - xtNuisance with B0 undone (the
    MM, which the challenge scales by ratios to tCr that differ a little between grey and white
    matter, and noise), and each subject's coefficient maps on them, in its brain.
    """
    M, out = MRSIChallengeDataModule(args.data_dir), Path(MM_DIR)
    out.mkdir(parents=True, exist_ok=True)

    def residual(name):
        aux = M.read_aux(name, 'meta')
        ph = np.exp(-2j * np.pi * aux['B0map'][..., None] * aux['t'])
        r = (M.read_component(name, 'all') - M.read_component(name, 'meta')
             - M.read_component(name, 'nuisance')) * ph
        return r.astype(np.complex128), aux['brainMask'] > 0

    gram = 0
    for name in MRSIChallengeDataModule.TRAIN_SUBJECTS[:-args.val]:     # never the validation's
        r, brain = residual(name)
        gram = gram + r[brain].conj().T @ r[brain]
    u = np.linalg.eigh(gram)[1][:, ::-1][:, :2]          # coefficients x @ u, signals u^H
    np.save(out / 'shapes.npy', u.conj().T)
    for name in MRSIChallengeDataModule.TRAIN_SUBJECTS:
        r, brain = residual(name)
        np.save(out / f'{name}.npy', np.moveaxis(np.where(brain[..., None], r @ u, 0), -1, 0)
                .astype(np.complex64))
    print(f"the challenge's MM of {len(MRSIChallengeDataModule.TRAIN_SUBJECTS)} subjects in {out}")


#: Speed options --tune compares on the heaviest condition.
TUNE_VARIANTS = {
    'fp32':                       ['--no-amp', '--no-compile', '--no-channels-last'],
    'bf16':                       ['--no-compile', '--no-channels-last'],
    'bf16+channels-last':         ['--no-compile'],
    'bf16+compile':               ['--no-channels-last'],
    'bf16+channels-last+compile': [],
}


def tune(parser, args):
    """Time each speed option on this GPU; print the fastest flags."""
    base = [sys.executable, __file__, '--bench', str(args.bench or 30),
            *passed_on(parser, args), *condition_argv('augmentrum', 'all', True)]
    rows = []
    for name, flags in TUNE_VARIANTS.items():
        print(f"{name:28s}", end=' ', flush=True)
        proc = subprocess.run(base + flags, capture_output=True, text=True)
        line = next((l for l in proc.stdout.splitlines() if 'ms/pull' in l), None)
        if line is None:
            print("failed:", (proc.stderr.strip().splitlines() or ['?'])[-1])
            continue
        print(line)
        rows.append((float(line.split('prefetched step')[1].split()[0]), name, flags))
    if not rows:
        sys.exit("no variant ran")
    step, name, flags = min(rows)
    print(f"\nfastest: {name}, {step:.0f} ms/step. Add to the ablation command: {' '.join(flags) or '(nothing)'}")


def grid(parser, args):
    """
    Every condition x seed, --per-gpu runs at a time on each of --gpus,
    started --stagger seconds apart. Finished runs (test.json) are skipped,
    interrupted ones resume; each run logs to <run>/run.log.
    """
    gpus = args.gpus if args.gpus else list(range(torch.cuda.device_count()))
    if not gpus:
        sys.exit("no GPU visible: the ablation needs at least one (or --device cpu for one run)")
    fetch_all(args)                     # once, before any run: no races between downloads

    common = passed_on(parser, args)
    jobs = []
    for seed in args.seeds:
        for condition in conditions():
            run_args = parser.parse_args(condition_argv(*condition) + ['--seed', str(seed)])
            out = Path(args.out_dir) / run_name(argparse.Namespace(
                **{**vars(args), **{k: getattr(run_args, k)
                                    for k in ('arm', 'spatial', 'noise', 'seed')}}))
            if not finished(out, args.steps):
                jobs.append((condition, seed, out))
    slots = [gpu for gpu in gpus for _ in range(args.per_gpu)]
    print(f"{len(jobs)} runs to do on GPUs {gpus}, {args.per_gpu} per GPU; "
          f"passed on: {' '.join(common) or '(defaults)'}")

    running, failed = {}, []
    while jobs or running:
        for slot, (proc, name) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                ok = proc.returncode == 0
                print(f"{time.strftime('%H:%M')}  {'done' if ok else 'FAILED':7s} {name}",
                      flush=True)
                if not ok:
                    failed.append(name)
        free = [i for i in range(len(slots)) if i not in running]
        if jobs and free:
            condition, seed, out = jobs.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, __file__, *condition_argv(*condition), '--seed', str(seed),
                   '--device', 'cuda', '--resume', *common]
            # each run sees only its own GPU, so nothing of it can land on another
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slots[free[0]]))
            running[free[0]] = (subprocess.Popen(cmd, stdout=open(out / 'run.log', 'a'),
                                                 stderr=subprocess.STDOUT, env=env), out.name)
            print(f"{time.strftime('%H:%M')}  started {out.name} on GPU {slots[free[0]]}",
                  flush=True)
            time.sleep(args.stagger)
            continue
        time.sleep(10)
    print(f"grid finished, {len(failed)} failed" + (f": {failed}" if failed else ""))
    summarize(args.out_dir)


def finished(out: Path, steps: int) -> bool:
    """Tested, at *steps* or more: a larger budget later resumes and retests the run."""
    log = out / 'log.csv'
    if not (out / 'test.json').exists() or not log.exists():
        return False
    last = log.read_text().strip().splitlines()[-1].split(',')[0]
    return last.isdigit() and int(last) >= steps


def summarize(out_dir):
    """
    Every finished run's test results in one table, <out_dir>/summary.csv:
    one row per run, weights (last/best), acceleration and test track.
    """
    rows = []
    for path in sorted(Path(out_dir).glob('*/test.json')):
        config = json.loads((path.parent / 'config.json').read_text())['args']
        for weights, results in json.loads(path.read_text()).items():
            for key, result in results.items():
                acc, track = key.split('/')
                rows.append({'run': path.parent.name, 'arm': config['arm'],
                             'spatial': config['spatial'], 'noise': config['noise'],
                             'seed': config['seed'], 'weights': weights,
                             'acceleration': acc[3:], 'track': track, **result['mean']})
    if not rows:
        print("no finished runs to summarize")
        return
    path = Path(out_dir) / 'summary.csv'
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} results of {len({r['run'] for r in rows})} runs in {path}")
    print("best weights, mean over tracks and accelerations:")
    runs = sorted({r['run'] for r in rows})
    for run in runs:
        mine = [r for r in rows if r['run'] == run and r['weights'] == 'best']
        print(f"  {run:48s} nrmse {np.mean([r['nrmse'] for r in mine]):.4f}   "
              f"ssim {np.mean([r['ssim'] for r in mine]):.4f}")


#*************#
#   figures   #
#*************#
# The paper's Deep-ER figures from a finished ablation (<out-dir>/figures/{main,appendix}), in the
# style of the COWS figures (scripts/svs_figures.py, section 'paper'): each figure on its own at
# the full A4 text width (MRM 6.92 in), text >= 7 pt,
# Paul Tol's colour-blind-safe colours (https://sronpersonalpages.nl/~pault/) with no augmentation
# grey and Augmentrum teal; the published method's own augmentation (phase only) warm, like the
# conventional tools there. Change one, change the other.
ARM_STYLE = {'none': ('No spectral augmentation', '#4D4D4D', 'o'),
             'native': ('Phase only (Deep-ER)', '#EE7733', 's'),
             'augmentrum': ('Augmentrum', '#009988', 'D')}
ARM_SHORT = {'none': 'No spectral', 'native': 'Phase only', 'augmentrum': 'Augmentrum'}
CONDITION_NAMES = {('none', False): 'No spatial', ('translation', False): 'Translation',
                   ('rotation', False): 'Rotation', ('zoom', False): 'Zoom',
                   ('anisotropic', False): 'Anisotropic zoom', ('shear', False): 'Shear',
                   ('flip', False): 'Left-right flip', ('all', False): 'All spatial',
                   ('none', True): 'Extra noise', ('all', True): 'All spatial + noise'}
#: ppm bands of the metabolite maps (|spectrum| summed over the band)
MAP_BANDS = {'NAA': (1.8, 2.2), 'tCr': (2.95, 3.1), 'tCho': (3.15, 3.3)}
COL1, COL2 = 3.42, 6.92                         # MRM single and double column (inches)
INK, DASH, REF_GREY = '#333333', (0, (3.5, 2)), '#A6A6A6'
#: Tol's 'BuRd' (diverging)
BURD = ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#F7F7F7', '#FDDBC7', '#F4A582', '#D6604D',
        '#B2182B']


def band_map(vol, sw, sf, band):
    """|spectrum| summed over a ppm *band* per voxel, from FIDs (..., T)."""
    spec = torch.fft.fftshift(torch.fft.ifft(vol, dim=-1), dim=-1)
    ppm = 4.7 - np.fft.fftshift(np.fft.fftfreq(vol.shape[-1], d=1.0 / sw)) / sf
    return spec[..., torch.as_tensor((ppm > band[0]) & (ppm < band[1]))].abs().sum(dim=-1)


#: Deep-ER's maps (Weiser et al. 2025, suppl.): the reconstruction kept at rank 40, then LCModel
#: over 1-4.2 ppm in every voxel. The basis is the challenge's own, the signals its data was made
#: of ("VtMeta", "VtMM" in each subject's .mat; VtMM's tenth column is a tCr reference, not a
#: macromolecule), two points (the acquisition delay) ahead of the data
#: (results/deep_er/tests/basis_align.py); maps add the components of each total.
LOW_RANK = 40
LCMODEL_PPM = (1.0, 4.2)
CHALLENGE_METABOLITES = ('Asp', 'GABA', 'Gln', 'Glu', 'Lac', 'Lac41', 'NAA', 'NAAG', 'PE', 'PE40',
                         'Tau', 'mIns', 'sIno', 'tCho', 'tCr', 'tCr39')
LCMODEL_MAPS = {'NAA': ('NAA', 'NAAG'), 'tCr': ('tCr', 'tCr39'), 'tCho': ('tCho',),
                'Glx': ('Glu', 'Gln'), 'mIns': ('mIns',)}
LCMODEL_WORKERS = 16
#: Voxels of each validation subject's middle slice LCModel fits at every evaluation.
LCMODEL_VAL_VOXELS = 128


def low_rank(fids, mask, rank: int = LOW_RANK):
    """FIDs (X, Y, Z, T) with the brain's kept at its *rank* strongest spatial x temporal
    components, Deep-ER's pipeline step between the reconstruction and the fit. In double
    precision: in single, near-equal components at the cut swap with the CPU's thread count."""
    u, s, vh = torch.linalg.svd(fids[mask].to(torch.complex128), full_matrices=False)
    out = fids.clone()
    out[mask] = ((u[:, :rank] * s[:rank]) @ vh[:rank]).to(fids.dtype)
    return out


def lcmodel_basis(data_dir, path: Path) -> Path:
    """The challenge's basis as an LCModel .BASIS at *path*, written once."""
    import h5py
    from lcmodel_wrapper.convert import write_basis
    if not path.exists():
        module = MRSIChallengeDataModule(data_dir)
        aux = module.read_aux('TestSub1', 'meta+mm')
        with h5py.File(module.mat_path('TestSub1', need_truth=True), 'r') as f:
            parts = [f[key][()] for key in ('VtMeta', 'VtMM')]
        fids = np.concatenate([p['real'] + 1j * p['imag'] for p in parts], axis=1)[2:, :-1].T
        names = [*CHALLENGE_METABOLITES, *(f'MM{i}' for i in range(1, len(fids) - 15))]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_basis(str(path), names, list(np.conj(fids)), float(np.diff(aux['t'][:2])[0]),
                    float(aux['hzpppm']), 0.0)               # LCModel's orientation, conjugated
    return path


_LCM = {}


def _lcmodel_worker(basis, points, sw, sf, workdir):
    """One PyLCModel per process, in a folder of its own, quiet."""
    from lcmodel_wrapper import PyLCModel
    from lcmodel_wrapper import control as lcm_control
    from lcmodel_wrapper.binaries import resolve_executable
    sys.stdout = open(os.devnull, 'w')
    folder = Path(workdir) / str(os.getpid())
    folder.mkdir()
    _LCM['fit'] = PyLCModel(
        str(basis), ppmlim=LCMODEL_PPM, conj=True, ignore='none', save_path=str(folder),
        path2exec=resolve_executable(allow_download=True, allow_docker=False, allow_build=False,
                                     cache_dir=os.path.abspath('data/lcmodel')),
        sample_points=points, bandwidth=sw, central_freq=sf,
        allow_download=False, allow_docker=False, allow_build=False)
    lcm_control.set_key(_LCM['fit'].control, 'nsimul', 0)   # the basis has its macromolecules


def _lcmodel_fit(fids):
    return _LCM['fit'].forward(fids)[0]


def lcmodel_maps(fids, mask, sw, sf, data_dir, fit=None, chunk: int = None) -> dict:
    """
    Deep-ER's maps of FIDs (X, Y, Z, T): the brain *mask* kept at rank LOW_RANK, every voxel of
    *fit* (a part of it, the whole by default) fitted by LCModel, *chunk* voxels per job (one
    job per worker by default); {total: (X, Y, Z)} for LCMODEL_MAPS, zero elsewhere.
    """
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    fit = mask if fit is None else fit
    basis = lcmodel_basis(data_dir, Path('data/lcmodel/challenge.basis'))
    rows = low_rank(fids, mask)[fit].numpy()
    chunk = chunk or max(1, -(-len(rows) // LCMODEL_WORKERS))
    with tempfile.TemporaryDirectory() as workdir, ProcessPoolExecutor(
            LCMODEL_WORKERS, initializer=_lcmodel_worker,
            initargs=(basis, rows.shape[1], sw, sf, workdir)) as pool:
        conc = np.concatenate(list(pool.map(_lcmodel_fit, [rows[i:i + chunk] for i in
                                                            range(0, len(rows), chunk)])))
    names = [*CHALLENGE_METABOLITES, *(f'MM{i}' for i in range(1, conc.shape[1] - 15))]
    maps = {}
    for total, parts in LCMODEL_MAPS.items():
        maps[total] = torch.zeros(fit.shape, dtype=torch.float64)
        maps[total][fit] = torch.as_tensor(sum(conc[:, names.index(p)] for p in parts))
    return maps


def figure_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8,
        'ytick.major.width': 0.8, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK,
        'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.5, 'lines.markersize': 4, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.pad_inches': 0.02})
    return plt


def save_figure(fig, out: Path, name: str):
    from svs_figures import title_case
    out.mkdir(parents=True, exist_ok=True)
    title_case(fig)
    fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out / f'{name}.pdf', dpi=600, bbox_inches='tight', facecolor='white')
    print(out / f'{name}.png')


def ablation_runs(out_dir) -> dict:
    """{(arm, spatial, noise): run folder} of every tested run (the first seed)."""
    runs = {}
    for path in sorted(Path(out_dir).glob('*/test.json')):
        a = json.loads((path.parent / 'config.json').read_text())['args']
        runs.setdefault((a['arm'], a['spatial'], a['noise']), path.parent)
    return runs


def test_mean(run: Path, metric: str, acc=None, weights: str = 'best') -> float:
    """A run's test *metric*, the mean over both tracks (and the accelerations, or at *acc*)."""
    results = json.loads((run / 'test.json').read_text())[weights]
    return float(np.mean([v['mean'][metric] for k, v in results.items()
                          if acc is None or k.split('/')[0] == f'acc{acc:g}']))


def selected(runs: dict) -> dict:
    """Per arm, the spatial condition with the best validation maps: {arm: (spatial, noise)}."""
    import pandas as pd
    best = {}
    for (arm, spatial, noise), run in runs.items():
        v = pd.read_csv(run / 'log.csv').val_maps.min()
        if arm not in best or v < best[arm][0]:
            best[arm] = (v, (spatial, noise))
    return {arm: cond for arm, (_, cond) in best.items()}


def figure_conditions(runs: dict, out: Path, name: str):
    """The test NRMSE and SSIM of every spatial condition (rows) and spectral arm (colour)."""
    from matplotlib.lines import Line2D
    plt = figure_style()
    conds = list(CONDITION_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.27 * len(conds) + 0.9), sharey=True)
    for ax, metric, xlabel in zip(axes, ('nrmse', 'ssim'), ('Test NRMSE', 'Test SSIM')):
        for i in range(0, len(conds), 2):
            ax.axhspan(i - 0.5, i + 0.5, color='#F2F2F2', lw=0, zorder=0)
        for (arm, (text, color, marker)), dy in zip(ARM_STYLE.items(), (-0.22, 0.0, 0.22)):
            pts = [(test_mean(runs[(arm, *c)], metric), i + dy) for i, c in enumerate(conds)
                   if (arm, *c) in runs]
            if pts:
                ax.plot(*zip(*pts), ls='none', marker=marker, color=color, ms=4.5, mec='white',
                        mew=0.4, zorder=3)
            if (arm, 'none', False) in runs:
                ax.axvline(test_mean(runs[(arm, 'none', False)], metric), color=color, lw=0.8,
                           alpha=0.5, zorder=1)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis='x', alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(range(len(conds)))
    axes[0].set_yticklabels([CONDITION_NAMES[c] for c in conds])
    axes[0].set_ylim(len(conds) - 0.5, -0.5)
    fig.legend(handles=[Line2D([], [], ls='none', marker=m, color=c, ms=4.5, label=t)
                        for t, c, m in ARM_STYLE.values()],
               loc='upper center', ncol=3, bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    save_figure(fig, out, name)
    plt.close(fig)


def figure_gain(runs: dict, out: Path, name: str):
    """
    What each spatial condition gains over no spatial augmentation within its arm: test NRMSE
    in percent (left, lower is better) and SSIM (right, higher is better); open marker the lowest
    test acceleration, filled the highest, the bar the range over all of them.
    """
    from matplotlib.lines import Line2D
    plt = figure_style()
    accs = EVALUATION['test_acc']
    conds = [c for c in CONDITION_NAMES if c != ('none', False)]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.3 * len(conds) + 0.9), sharey=True)
    for ax, metric, xlabel, change in (
            (axes[0], 'nrmse', 'Test NRMSE against no spatial augmentation [%]',
             lambda v, b: 100 * (v - b) / b),
            (axes[1], 'ssim', 'Test SSIM against no spatial augmentation', lambda v, b: v - b)):
        for i in range(0, len(conds), 2):
            ax.axhspan(i - 0.5, i + 0.5, color='#F2F2F2', lw=0, zorder=0)
        for (arm, (_, color, marker)), dy in zip(ARM_STYLE.items(), (-0.22, 0.0, 0.22)):
            if (arm, 'none', False) not in runs:
                continue
            base = np.array([test_mean(runs[(arm, 'none', False)], metric, acc=a) for a in accs])
            for i, cond in enumerate(conds):
                if (arm, *cond) not in runs:
                    continue
                d = change(np.array([test_mean(runs[(arm, *cond)], metric, acc=a) for a in accs]),
                           base)
                ax.plot([d.min(), d.max()], [i + dy] * 2, color=color, lw=3.2, alpha=0.25,
                        solid_capstyle='round', zorder=2)
                ax.plot(d[0], i + dy, marker, color=color, mfc='white', mew=1.1, ms=4.2, zorder=3)
                ax.plot(d[-1], i + dy, marker, color=color, ms=4.2, mec='white', mew=0.4, zorder=4)
        ax.axvline(0, color=INK, lw=0.9, zorder=1)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis='x', alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(range(len(conds)))
    axes[0].set_yticklabels([CONDITION_NAMES[c] for c in conds])
    axes[0].set_ylim(len(conds) - 0.5, -0.5)
    handles = [Line2D([], [], ls='none', marker=m, color=c, ms=4.5, label=t)
               for t, c, m in ARM_STYLE.values()]
    handles += [Line2D([], [], ls='none', marker='o', mfc='white', color=INK, mew=1.1, ms=4.2,
                       label=f'Acceleration {accs[0]:g}'),
                Line2D([], [], ls='none', marker='o', color=INK, ms=4.2,
                       label=f'Acceleration {accs[-1]:g}'),
                Line2D([], [], color=INK, lw=3.2, alpha=0.25,
                       label=f'Range over {accs[0]:g}–{accs[-1]:g}')]
    fig.legend(handles=handles, loc='upper center', ncol=6, bbox_to_anchor=(0.55, 1.02),
               handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    save_figure(fig, out, name)
    plt.close(fig)


def figure_acceleration(runs: dict, metric: str, ylabel: str, out: Path, name: str):
    """The test score against the acceleration, every run: one panel per spatial condition,
    one line per spectral arm."""
    from matplotlib.lines import Line2D
    plt = figure_style()
    accs = EVALUATION['test_acc']
    conds = list(CONDITION_NAMES)
    fig, axes = plt.subplots(2, 5, figsize=(COL2, 2.85), sharex=True, sharey=True)
    for ax, cond in zip(axes.ravel(), conds):
        for arm, (_, color, marker) in ARM_STYLE.items():
            if (arm, *cond) in runs:
                ax.plot(accs, [test_mean(runs[(arm, *cond)], metric, acc=a) for a in accs],
                        '-', marker=marker, color=color, ms=3.4, lw=1.1, mec='white', mew=0.3)
        ax.set_title(CONDITION_NAMES[cond], fontsize=7, pad=3)
        ax.set_xticks(accs)
        ax.grid(True, axis='y', alpha=0.25, lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel('Acceleration')
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ms=3.4, lw=1.2, label=t)
                        for t, c, m in ARM_STYLE.values()],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=0.4)
    save_figure(fig, out, name)
    plt.close(fig)


def figure_curves(runs: dict, out: Path, name: str):
    """Validation NRMSE over training, one panel per spatial condition, one line per arm."""
    import pandas as pd
    from matplotlib.lines import Line2D
    plt = figure_style()
    conds = list(CONDITION_NAMES)
    fig, axes = plt.subplots(2, 5, figsize=(COL2, 3.2), sharex=True, sharey=True)
    for ax, cond in zip(axes.ravel(), conds):
        for arm, (_, color, _) in ARM_STYLE.items():
            if (arm, *cond) in runs:
                d = pd.read_csv(runs[(arm, *cond)] / 'log.csv')
                ax.plot(d.step / 1e3, d.val_nrmse, color=color, lw=1.1)
        ax.set_title(CONDITION_NAMES[cond], fontsize=7, pad=3)
        ax.grid(True, axis='y', alpha=0.25, lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel('Steps [thousands]')
    for ax in axes[:, 0]:
        ax.set_ylabel('Validation NRMSE')
    fig.legend(handles=[Line2D([], [], color=c, lw=1.4, label=t) for t, c, _ in ARM_STYLE.values()],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=0.4)
    save_figure(fig, out, name)
    plt.close(fig)


def figure_subjects(runs: dict, acc: float, out: Path, name: str):
    """
    Per test subject at one acceleration (rows: both tracks), NRMSE and SSIM side by side: each
    arm without spatial augmentation (open) and with its validation-selected spatial condition
    (filled).
    """
    from matplotlib.lines import Line2D
    plt = figure_style()
    pick = selected(runs)
    names = list(MRSIChallengeDataModule.TRACK1_SUBJECTS + MRSIChallengeDataModule.TRACK2_SUBJECTS)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.27 * len(names) + 0.9), sharey=True)
    for ax, metric, xlabel in zip(axes, ('nrmse', 'ssim'), ('Test NRMSE', 'Test SSIM')):
        per = {}
        for key, run in runs.items():
            results = json.loads((run / 'test.json').read_text())['best']
            per[key] = {s: v[metric] for k, r in results.items()
                        if k.split('/')[0] == f'acc{acc:g}' for s, v in r['subjects'].items()}
        for i in range(0, len(names), 2):
            ax.axhspan(i - 0.5, i + 0.5, color='#F2F2F2', lw=0, zorder=0)
        for (arm, (_, color, marker)), dy in zip(ARM_STYLE.items(), (-0.22, 0.0, 0.22)):
            for cond, face in ((('none', False), 'white'), (pick.get(arm), color)):
                key = (arm, *(cond or ()))
                pts = [(per[key][s], i + dy) for i, s in enumerate(names)
                       if key in per and s in per[key]]
                if pts:
                    ax.plot(*zip(*pts), ls='none', marker=marker, color=color, mfc=face,
                            mew=0.9, ms=4.5, zorder=3)
        ax.axhline(len(MRSIChallengeDataModule.TRACK1_SUBJECTS) - 0.5, color='#A6A6A6', lw=0.6)
        ax.set_xlabel(f'{xlabel}, acceleration {acc:g}')
        ax.grid(True, axis='x', alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    handles = ([Line2D([], [], ls='none', marker=m, color=c, ms=4.5, label=t)
                for t, c, m in ARM_STYLE.values()]
               + [Line2D([], [], ls='none', marker='o', color=INK, mfc='white', ms=4.5,
                         label='No spatial'),
                  Line2D([], [], ls='none', marker='o', color=INK, ms=4.5,
                         label='Best spatial (validation)')])
    fig.legend(handles=handles, loc='upper center', ncol=5, bbox_to_anchor=(0.55, 1.02),
               handletextpad=0.1, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    save_figure(fig, out, name)
    plt.close(fig)


@torch.no_grad()
def reconstruct(runs: dict, subject: str, track: str, acc: float, device, chunk: int = 8,
                pull: int = 48):
    """
    One test subject's whole FID at one acceleration, coil-combined (X, Y, Z, T): the truth, the
    undersampled input and each run's reconstruction (best weights), in the input's units. The
    FID goes through the fixed test chain *pull* timepoints at a time (a whole-FID pull needs
    ~40 GB of RAM); the fixed seed gives every slice the same coils and trajectory.
    Returns ({key: FIDs}, spectral width, spectrometer frequency).
    """
    # runs from before --target and --output trained with what they now default to
    args = argparse.Namespace(**{'target': 'clean', 'output': 'image',
                                 **json.loads((next(iter(runs.values())) / 'config.json')
                                              .read_text())['args']})
    models = {}
    for key, run in runs.items():
        output = json.loads((run / 'config.json').read_text())['args'].get('output', 'image')
        models[key] = DeepER(n_coils=args.n_coils, n_layers=args.n_layers,
                             from_kspace=output == 'kspace').to(device).eval()
        models[key].load_state_dict(torch.load(run / 'best.pt', map_location=device))
    as_complex = lambda v: torch.complex(v[:, 0].float(), v[:, 1].float())
    out = {k: [] for k in ('truth', 'input', *models)}
    lo, n_total = 0, None
    while n_total is None or lo < n_total:
        timepoints = range(lo, lo + pull if n_total is None else min(lo + pull, n_total))
        aug, split = fixed_set(args, torch.device('cpu'), f'test_{track}', [subject], acc,
                               timepoints)
        nii = aug.splits[split][0].nifti_list[0]
        n_total, sw, sf = nii.shape[3], 1.0 / nii.dwelltime, nii.spectrometer_frequency[0]
        coil = next(s for s in aug.pipelines[split].steps if isinstance(s, CoilSampler))
        field = next(s for s in aug.pipelines[split].steps if isinstance(s, FieldMap))
        x, truth = next(iter(aug.dataloader(split=split, framework='pytorch')))
        sense = torch.as_tensor(coil.last_maps_, dtype=torch.cfloat, device=device)
        y = next(s for s in aug.pipelines[split].steps if isinstance(s, Acquisition)).last_target_
        x, y, truth = x[0], y[0], truth[0]
        b0 = field.phasor(timepoints, device)
        for c in range(0, x.shape[3], chunk):
            at = lambda v: v[:, :, :, c:c + chunk].to(device, torch.cfloat)
            b = make_batch(at(x), at(y), sense, b0[c:c + chunk], at(truth))
            scale = b['scale'][:, 0]
            out['truth'].append((as_complex(b['img_truth']) * scale).cpu())
            out['input'].append((as_complex(b['inputs_img']) * scale).cpu())
            for key, model in models.items():
                with torch.autocast('cuda', dtype=torch.bfloat16,
                                    enabled=args.amp and device.type == 'cuda'):
                    reco, _ = model(b['inputs_img'], b['inputs_kspace'], b['sense'])
                out[key].append((as_complex(reco) * scale).cpu())
        del aug, x, y
        lo += len(timepoints)
    return {k: torch.cat(v).permute(1, 2, 3, 0) for k, v in out.items()}, sw, sf


def brain_mask(truth, sw, sf):
    """Where the true NAA map exceeds 5 % of its 99th percentile (the test truth carries
    macromolecules outside the head too)."""
    naa = band_map(truth, sw, sf, MAP_BANDS['NAA'])
    return naa > 0.05 * torch.quantile(naa.flatten(), 0.99)


def arm_order(runs):
    return sorted(runs, key=lambda k: list(ARM_STYLE).index(k[0]))


def figure_maps(runs: dict, fitted: dict, mask, metabolite: str, acc: float, out: Path,
                name: str):
    """
    A metabolite map, middle slice: truth, input and each arm's reconstruction (top), their
    signed error over the truth's 99th percentile (bottom), NRMSE in the brain under each.
    *fitted* holds each one's LCModel maps ("lcmodel_maps") over *mask*, the brain of that slice.
    """
    from matplotlib.colors import LinearSegmentedColormap
    plt = figure_style()
    maps = {k: v[metabolite] for k, v in fitted.items()}
    z = mask.shape[2] // 2
    top = float(torch.quantile(maps['truth'][mask], 0.99))
    keys = ['input'] + sorted((k for k in fitted if k not in ('truth', 'input')),
                              key=lambda k: list(ARM_STYLE).index(k[0]))
    err = {k: (maps[k] - maps['truth']) / top for k in keys}
    nrmse = {k: float(((maps[k] - maps['truth'])[mask] ** 2).sum().sqrt()
                      / (maps['truth'][mask] ** 2).sum().sqrt()) for k in keys}
    lim = float(max(torch.quantile(e[mask].abs(), 0.99) for e in err.values()))
    div = LinearSegmentedColormap.from_list('BuRd', BURD)
    show = lambda m: np.where(mask[:, :, z].numpy(), m[:, :, z].numpy(), np.nan).T
    fig, axes = plt.subplots(2, len(keys) + 1, figsize=(COL2, 3.25))
    titles = {'truth': ('Truth\n', INK), 'input': (f'Input\nacceleration {acc:g}', INK)}
    for key in runs:
        titles[key] = (f'{ARM_SHORT[key[0]]}\n{CONDITION_NAMES[key[1:]].lower()}',
                       ARM_STYLE[key[0]][1])
    for ax, key in zip(axes[0], ['truth'] + keys):
        im = ax.imshow(show(maps[key]), cmap='magma', vmin=0, vmax=top, origin='lower')
        ax.set_title(titles[key][0], color=titles[key][1], fontsize=7, pad=3,
                     fontweight='bold' if key in runs else None)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.015, pad=0.01,
                 label=f'{metabolite} [a.u.]')
    for ax, key in zip(axes[1, 1:], keys):
        em = ax.imshow(show(err[key]), cmap=div, vmin=-lim, vmax=lim, origin='lower')
        ax.set_xlabel(f'NRMSE {nrmse[key]:.3f}')
    fig.colorbar(em, ax=axes[1].tolist(), fraction=0.015, pad=0.01,
                 label='Error / true 99th percentile')
    axes[1, 0].axis('off')
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    save_figure(fig, out, name)
    plt.close(fig)


def figure_maps_acceleration(runs: dict, fitted: dict, mask, metabolite: str, out: Path,
                             name: str):
    """A metabolite map, middle slice, at every test acceleration (columns): the undersampled
    input and each arm's reconstruction (rows), the truth top left; NRMSE in the brain under
    each. *fitted* holds, per acceleration, each one's LCModel maps over *mask*."""
    plt = figure_style()
    accs = sorted(fitted)
    truth = fitted[accs[0]]['truth'][metabolite]
    z = mask.shape[2] // 2
    top = float(torch.quantile(truth[mask], 0.99))
    show = lambda m: np.where(mask[:, :, z].numpy(), m[:, :, z].numpy(), np.nan).T
    rows = ['input'] + arm_order(runs)
    fig, axes = plt.subplots(len(rows), len(accs) + 1, figsize=(COL2, 1.6 * len(rows)))
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    im = axes[0, 0].imshow(show(truth), cmap='magma', vmin=0, vmax=top, origin='lower')
    axes[0, 0].set_title('Truth', fontsize=7, pad=3)
    for ax in axes[1:, 0]:
        ax.axis('off')
    for c, acc in enumerate(accs, start=1):
        axes[0, c].set_title(f'Acceleration {acc:g}', fontsize=7, pad=3)
        for r, key in enumerate(rows):
            m = fitted[acc][key][metabolite]
            axes[r, c].imshow(show(m), cmap='magma', vmin=0, vmax=top, origin='lower')
            err = float(((m - truth)[mask] ** 2).sum().sqrt() / (truth[mask] ** 2).sum().sqrt())
            axes[r, c].set_xlabel(f'NRMSE {err:.3f}', fontsize=6.5, labelpad=1)
    for r, key in enumerate(rows):
        text, color = (('Input', INK) if key == 'input' else
                       (f'{ARM_SHORT[key[0]]}\n{CONDITION_NAMES[key[1:]].lower()}',
                        ARM_STYLE[key[0]][1]))
        axes[r, 1].text(-0.08, 0.5, text, transform=axes[r, 1].transAxes, rotation=90,
                        ha='right', va='center', color=color, fontsize=7,
                        fontweight='bold' if key != 'input' else None)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02,
                 label=f'{metabolite} [a.u.]')
    save_figure(fig, out, name)
    plt.close(fig)


def figure_spectra(runs: dict, fids: dict, sw, sf, acc: float, out: Path, name: str,
                   percentiles=(90, 30)):
    """Spectra of two voxels of the middle slice (the true NAA map's 90th and 30th percentile in
    the brain): the truth, the input and each arm's reconstruction, |spectrum| over the truth's
    maximum; where the voxels are, on the true NAA map (left)."""
    plt = figure_style()
    mask = brain_mask(fids['truth'], sw, sf)
    z = mask.shape[2] // 2
    naa = band_map(fids['truth'], sw, sf, MAP_BANDS['NAA'])[:, :, z]
    inside = torch.nonzero(mask[:, :, z])
    vals = naa[mask[:, :, z]]
    voxels = [tuple(inside[int(torch.argmin((vals - torch.quantile(vals, p / 100)).abs()))]
                    .tolist()) for p in percentiles]
    ppm = 4.7 - np.fft.fftshift(np.fft.fftfreq(fids['truth'].shape[-1], d=1.0 / sw)) / sf
    band = (ppm > 1.0) & (ppm < 4.2)
    spectrum = lambda v: torch.fft.fftshift(torch.fft.ifft(v), dim=-1).abs().numpy()[band]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw=dict(width_ratios=(0.7, 2, 2)))
    axes[0].imshow(np.where(mask[:, :, z].numpy(), naa.numpy(), np.nan).T, cmap='magma',
                   origin='lower')
    markers = (('o', '○'), ('s', '□'))
    for (x, y), (marker, _) in zip(voxels, markers):
        axes[0].plot(x, y, marker, ms=5, mfc='none', mec='black', mew=1.2)
    axes[0].set_title('True NAA', fontsize=7, pad=3)
    axes[0].axis('off')
    lines = [('truth', 'Truth', 'black', 1.1), ('input', f'Input, acceleration {acc:g}', REF_GREY,
                                                 0.8)]
    lines += [(k, ARM_STYLE[k[0]][0], ARM_STYLE[k[0]][1], 1.1) for k in arm_order(runs)]
    for ax, (x, y), (_, symbol), p in zip(axes[1:], voxels, markers, percentiles):
        scale = spectrum(fids['truth'][x, y, z]).max()
        for key, text, color, lw in lines:
            ax.plot(ppm[band], spectrum(fids[key][x, y, z]) / scale, color=color, lw=lw,
                    label=text)
        ax.set_xlim(4.2, 1.0)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Chemical shift [ppm]')
        ax.set_title(f'Voxel {symbol}: {p}th percentile of true NAA', fontsize=7,
                     loc='left', pad=3)
    fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', ncol=len(lines),
               bbox_to_anchor=(0.55, 1.0), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.8)
    save_figure(fig, out, name)
    plt.close(fig)


def figures(args):
    """Every Deep-ER figure of the paper, from the finished runs in --out-dir."""
    runs = ablation_runs(args.out_dir)
    if not runs:
        print(f"no tested runs in {args.out_dir}")
        return
    main_dir = Path(args.out_dir) / 'figures' / 'main'
    appendix = Path(args.out_dir) / 'figures' / 'appendix'
    figure_conditions(runs, main_dir, 'fig_deep_er_conditions')
    figure_gain(runs, main_dir, 'fig_deep_er_gain')
    figure_acceleration(runs, 'nrmse', 'Test NRMSE', main_dir, 'fig_deep_er_acceleration')
    figure_acceleration(runs, 'ssim', 'Test SSIM', appendix, 'fig_deep_er_acceleration_ssim')
    figure_curves(runs, appendix, 'fig_deep_er_curves')
    figure_subjects(runs, 4.0, appendix, 'fig_deep_er_subjects')
    device = torch.device(args.device if args.device else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    pick = {(arm, *cond): runs[(arm, *cond)] for arm, cond in selected(runs).items()}
    subject = MRSIChallengeDataModule.TRACK1_SUBJECTS[0]
    by_acc = {}
    for acc in EVALUATION['test_acc']:
        by_acc[acc], sw, sf = reconstruct(pick, subject, 'track1', acc, device)
    # Deep-ER's maps (LCModel) of the middle slice's brain, the truth's fitted once
    brain = brain_mask(by_acc[4.0]['truth'], sw, sf)
    mask = brain.clone()
    mask[..., torch.arange(mask.shape[2]) != mask.shape[2] // 2] = False
    fit = lambda v: lcmodel_maps(v, brain, sw, sf, args.data_dir, fit=mask)
    truth = fit(by_acc[4.0]['truth'])
    fitted = {acc: {'truth': truth, **{k: fit(v) for k, v in fids.items() if k != 'truth'}}
              for acc, fids in by_acc.items()}
    for metabolite, where in (('NAA', main_dir), ('tCr', appendix), ('tCho', appendix)):
        figure_maps(pick, fitted[4.0], mask, metabolite, 4.0, where,
                    f'fig_deep_er_maps_{metabolite}')
    figure_maps_acceleration(pick, fitted, mask, 'NAA', main_dir,
                             'fig_deep_er_maps_acceleration')
    figure_spectra(pick, by_acc[4.0], sw, sf, 4.0, main_dir, 'fig_deep_er_spectra')


#**********#
#   main   #
#**********#
def main():
    parser = argparse.ArgumentParser(
        description="Train a Deep-ER-style network on MRSI Challenge data with Augmentrum.")
    parser.add_argument('--data-dir', default='data/mrsi_challenge',
                        help="Release root; missing subjects are fetched from Zenodo.")
    parser.add_argument('--out-dir', default='results/deep_er/ablation')
    parser.add_argument('--arm', choices=sorted(ARMS), default=None,
                        help="Train this one condition. Without it, the whole ablation runs.")
    parser.add_argument('--spatial', choices=('none',) + SPATIAL_KINDS + ('all',),
                        default=None, help="Spatial transform(s) on top of the arm (default "
                                           "none).")
    parser.add_argument('--paul', action='store_true',
                        help="Deep-ER's own spatial augmentation (PAUL), in image space.")
    parser.add_argument('--swap', action='store_true',
                        help="Each spatial augmentation in the other's place: --paul before the "
                             "coils, --spatial after the reconstruction.")
    parser.add_argument('--interpolation', choices=('linear', 'sinc'), default='linear',
                        help="How the spatial transforms read between the voxels: linear blends "
                             "the neighbours and their noise away; sinc keeps the noise level.")
    parser.add_argument('--noise', action='store_true',
                        help="Extra noise, level drawn per pull (INPUT_NOISE), in the input and "
                             "the target alike: in the coil images, before the acquisition.")
    parser.add_argument('--trajectory', choices=sorted(TRAJECTORIES),
                        default='eccentric-stack')
    parser.add_argument('--ksp-mode', choices=['nufft', 'gridded'], default='nufft',
                        help="Faithful NUFFT round trip, or cheaper gridded rasterization.")
    parser.add_argument('--train', type=int, default=19,
                        help="Contest subjects for training.")
    parser.add_argument('--val', type=int, default=5)
    parser.add_argument('--test', nargs='*', choices=['track1', 'track2'],
                        default=['track1', 'track2'],
                        help="Test sets to evaluate at the end; pass --test alone for none.")
    parser.add_argument('--n-coils', type=int, default=32)
    parser.add_argument('--n-layers', type=int, default=10,
                        help="Interlacer layers (paper: 10).")
    parser.add_argument('--n-timepoints', type=int, default=4,
                        help="FID timepoints per batch (one volume each pull).")
    parser.add_argument('--crop-t', type=int, default=None,
                        help="Debug: truncate the FID to this many points first.")
    parser.add_argument('--trajectories', type=int, default=19,
                        help="Training acquisitions come from a bank of this many trajectories, "
                             "like scans of as many subjects; 0 places the circles anew every pull.")
    parser.add_argument('--fixed-scans', action='store_true',
                        help="One acquired scan per training subject (SCAN_SEED): its coils, "
                             "noise, baseline, trajectory and mask the same in every pull, the "
                             "spatial transforms on the noisy scan; needs --target noisy.")
    parser.add_argument('--free', nargs='+', choices=FREE, default=(),
                        help="With --fixed-scans: these parts of the scan still drawn anew "
                             "every pull.")
    parser.add_argument('--free-masks', action='store_true',
                        help="With --fixed-scans: the dropped shots still drawn anew every pull "
                             "(retrospective undersampling of the scan).")
    parser.add_argument('--acc-low', type=int, default=1,
                        help="Accelerations are integers drawn uniformly in [low, high].")
    parser.add_argument('--acc-high', type=int, default=6)
    parser.add_argument('--noise-sigma-k', type=float, default=0.0,
                        help="k-space noise on the training input's samples (--target truth or "
                             "clean). 0, as Deep-ER trains: its water data is noise-free next to "
                             "its signal. 4.92e-4 gives the fully sampled input the challenge's "
                             "own noise before the Hamming window, SD 1.0e-3 per real and "
                             "imaginary part, which every validation and test input carries "
                             "(EVALUATION).")
    parser.add_argument('--target', choices=['truth', 'clean', 'noisy'], default='truth',
                        help="truth: the noise-free signal restricted to the k-space the "
                             "trajectory covers, what a perfect reconstruction of the fully "
                             "sampled scan gives (Deep-ER's target, by TGV-ER); clean: the "
                             "fully sampled gridding reconstruction of the noise-free signal; "
                             "noisy: the same with the acquisition's noise in the coil images.")
    parser.add_argument('--output', choices=['image', 'kspace'], default='kspace',
                        help="The branch the reconstruction comes from (the paper's: kspace).")
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--steps', type=int, default=20_000,
                        help="Training steps per run (one pull of 4 timepoints each).")
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                        help="bfloat16 convolutions; FFTs and the loss stay float32.")
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True,
                        help="torch.compile the model: fuses the elementwise work around "
                             "the FFTs and convolutions.")
    parser.add_argument('--pool-on-gpu', action=argparse.BooleanOptionalAction, default=None,
                        help="Keep the training subjects on the GPU (0.4 GB each). "
                             "Default: when it has room for them and 16 GB more.")
    parser.add_argument('--channels-last', action=argparse.BooleanOptionalAction, default=True,
                        help="Channels-last 3-D layout: cuDNN convolves without transposing.")
    parser.add_argument('--prefetch', type=int, default=2,
                        help="Batches built ahead in a background thread.")
    parser.add_argument('--val-on-cpu', action='store_true',
                        help="Keep the fixed validation batches in host memory.")
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb-project', default='deep-er')
    parser.add_argument('--wandb-entity', default='augmentrum')
    parser.add_argument('--dry-run', action='store_true',
                        help="One batch through data, model, loss and backward; no training.")
    parser.add_argument('--bench', type=int, default=0,
                        help="Time this many data pulls and steps, then exit.")
    parser.add_argument('--preview', action='store_true',
                        help="Render the configured pipeline on subject 0 (images, "
                             "trajectory, mask, spectra, NAA maps) and exit — for "
                             "hand-tuning modules and RANGES.")
    parser.add_argument('--figures', action='store_true',
                        help="Render the paper's figures from the finished runs in --out-dir "
                             "(<out-dir>/figures), then exit.")
    parser.add_argument('--fetch', action='store_true',
                        help="Download every subject of the ablation once, then exit.")
    parser.add_argument('--challenge-mm', action='store_true',
                        help="Build the challenge's macromolecules of every contest subject "
                             "(MM_DIR) once, then exit.")
    parser.add_argument('--tune', action='store_true',
                        help="Time the speed options on this GPU and print the fastest flags.")
    parser.add_argument('--gpus', type=int, nargs='+', default=None,
                        help="GPUs for the ablation (default: every visible one).")
    parser.add_argument('--per-gpu', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--stagger', type=int, default=60,
                        help="Seconds between ablation run starts.")

    args = parser.parse_args()
    one_run = args.arm is not None or args.dry_run or args.bench or args.preview
    if args.figures:
        figures(args)
    elif args.fetch:
        fetch_all(args)
    elif args.challenge_mm:
        challenge_mm(args)
    elif args.tune:
        tune(parser, args)
    elif not one_run:
        grid(parser, args)
    else:
        args.arm = args.arm or 'augmentrum'
        args.spatial = args.spatial or 'none'
        train(args)


if __name__ == '__main__':
    main()
