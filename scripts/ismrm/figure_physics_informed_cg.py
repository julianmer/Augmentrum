#!/usr/bin/env python3
"""
Physics-informed CG reconstruction experiment, per AUGMENTRUM_PLUS_CG_RECON_HANDOVER.md.

Reuses the SAME anatomy, maps, measured GIRF, and spiral trajectory as
scripts/spatial_physics_ablation.py (handover section 10 - "reuse the same setup... so the
figures form a pair") via RepoAdapter, and the SAME real physics phase terms
(_MultiShotStaticOffResonancePhase, _MultiShotConcomitantPhase, GradientNonlinearityPhase) rather
than reimplementing them - only the ENCODING/RECONSTRUCTION architecture (LinearMRIOperator + CG)
is new.

One reference dataset y_ref is generated ONCE with the full-physics operator (handover section
11); every reconstruction below (cumulative R0-R5, leave-one-out) solves against that SAME
y_ref, using the SAME CG budget (handover section 15), and is scored against x_true AND against
y_ref via the common/reference-model residual (handover section 14) - not each solver's own
native residual, which can converge perfectly to the wrong inverse problem.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

from augmentrum.reconstruction.linear_operator import (  # noqa: E402
    LinearMRIOperator, PhysicsConfig, _GIRFTrajectoryErrorPhase,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402


def _prepare_context(adapter: "spa.RepoAdapter", inputs: "spa.FigureInputs", n_coils: int = 8) -> Dict:
    nx = ny = inputs.anatomy.shape[0]
    b0_tesla = float(getattr(adapter, "_field_strength_t", 3.0))
    device = adapter.device

    spiral = adapter.get_spiral(nx, inputs.fov_m)
    k_nominal = spiral["k_nominal"]
    ndim, T = k_nominal.shape
    dt_s = spiral["dt_s"]
    gradients_per_shot = spiral["gradients_per_shot"]
    n_shots = spiral["n_shots"]
    samples_per_shot = T // n_shots

    measured = adapter.load_bacon_measured_girf()
    dk_error = (measured.dk_error.permute(0, 2, 1).reshape(-1, ndim)
               .numpy().astype(np.float64).T)
    k_actual = k_nominal + dk_error

    positions_cpu = adapter.gs.make_grid_2d(nx, ny, inputs.fov_m, inputs.fov_m,
                                            z=adapter._slice_offset_m)
    positions = positions_cpu.to(device)

    x_true = torch.from_numpy(adapter._flatten(inputs.anatomy).astype(np.complex128)).to(device)
    b1plus_map = torch.from_numpy(adapter._flatten(inputs.b1_rel).astype(np.complex128)).to(device)
    b0_hz_flat = adapter._flatten(inputs.b0_hz).astype(np.float64)

    # Synthetic multi-coil receive array (augmentrum.sampling.coil_sampling.Birdcage - built from
    # pure grid geometry, no data/download needed; RSS-normalized to 1). Testing whether real
    # coil-sensitivity diversity resolves the single-coil CG instability found for B0-without-GIRF
    # configurations (see CG_FITTING_STATUS.md) - single-coil non-Cartesian reconstruction lacks
    # the implicit conditioning multi-coil parallel imaging normally provides, which may be why
    # that instability doesn't resemble everyday (always multi-coil) clinical reconstruction.
    from augmentrum.sampling.coil_sampling import Birdcage
    coil_grid = Birdcage(n_coils=n_coils, radius=1.5).maps(
        (nx, ny, 1), rng=np.random.default_rng(0))[:, :, 0, :]   # (nx, ny, n_coils)
    coil_map = torch.from_numpy(np.stack(
        [adapter._flatten(coil_grid[:, :, c]) for c in range(n_coils)], axis=0
    ).astype(np.complex128)).to(device)   # (n_coils, N)

    # Plain numpy, NOT a device tensor: GriddingNUFFT.forward/adjoint call np.asarray(coords)
    # internally (augmentrum/sampling/kspace_reconstructor.py's _for_interpolator), which fails
    # outright on a CUDA tensor - this is independent of whatever device the image/position
    # tensors passed through LinearMRIOperator itself are on.
    kmax_xy = nx / (2.0 * inputs.fov_m)
    coords_nominal = (k_nominal.T[:, :2] / (2.0 * kmax_xy)).astype(np.float32)
    coords_actual = (k_actual.T[:, :2] / (2.0 * kmax_xy)).astype(np.float32)
    t_axis = (torch.arange(T, dtype=torch.float64) * dt_s).to(device)

    b0_term = spa._MultiShotStaticOffResonancePhase(
        torch.from_numpy(b0_hz_flat).to(device), n_shots, samples_per_shot, dt_s)
    concomitant_term = spa._MultiShotConcomitantPhase(gradients_per_shot, dt_s, b0_tesla)

    gnl_coeffs = adapter._load_gnl_coefficients()
    if adapter._gnl_coefficient_scale != 1.0:
        gnl_coeffs = gnl_coeffs._replace(**{
            f: getattr(gnl_coeffs, f) * adapter._gnl_coefficient_scale
            for f in gnl_coeffs._fields if f != "R0_m"
        })
    gnl_term_nominal = adapter._GradientNonlinearityPhase(gnl_coeffs, k_nominal, max_order=9)
    gnl_term_actual = adapter._GradientNonlinearityPhase(gnl_coeffs, k_actual, max_order=9)

    # GIRF trajectory error as a phase term, NOT a second NUFFT trajectory - see
    # augmentrum.reconstruction.linear_operator's _GIRFTrajectoryErrorPhase/PhysicsConfig
    # docstrings for the exact algebraic identity this relies on. dk_error is in the SAME
    # cycles/m units as k_nominal/k_actual; positions are in meters, so phi = -2*pi*dk.r is in
    # radians, matching every other phase term here.
    girf_term = _GIRFTrajectoryErrorPhase(torch.from_numpy(dk_error).double().to(device))

    nufft = adapter._GriddingNUFFT((nx, ny), osf=2.0)

    return dict(
        nx=nx, ny=ny, im_size=(nx, ny), device=device, T=T, dt_s=dt_s, n_shots=n_shots,
        positions=positions, x_true=x_true, b1plus_map=b1plus_map, t_axis=t_axis,
        coords_nominal=coords_nominal, coords_actual=coords_actual, nufft=nufft,
        b0_term=b0_term, concomitant_term=concomitant_term, girf_term=girf_term,
        gnl_term_nominal=gnl_term_nominal, gnl_term_actual=gnl_term_actual, coil_map=coil_map,
        k_nominal_raw=k_nominal,   # (ndim, T) numpy, cycles/m - only _generate_reference_exact
                                   # needs this (spa.gmx.ForwardOperator's own "k_nominal" arg);
                                   # everything else uses the normalized coords_nominal/coords_actual
    )


def _operator_from_context(ctx: Dict, config: PhysicsConfig) -> LinearMRIOperator:
    gnl_term = ctx["gnl_term_actual"] if config.girf else ctx["gnl_term_nominal"]
    op = LinearMRIOperator(
        positions=ctx["positions"], t=ctx["t_axis"],
        k_nominal=ctx["coords_nominal"],   # NUFFT always grids on k_nominal, regardless of config.girf
        gridding_nufft=ctx["nufft"], im_size=ctx["im_size"],
        b1plus_map=ctx["b1plus_map"] if config.b1plus else None,
        coil_map=ctx["coil_map"],
        b0_term=ctx["b0_term"], concomitant_term=ctx["concomitant_term"], gnl_term=gnl_term,
        girf_term=ctx["girf_term"],
        config=config,
    )
    return op.prepare()


def _generate_reference_exact(adapter: "spa.RepoAdapter", ctx: Dict, config: PhysicsConfig,
                              n_coils: int = 8) -> torch.Tensor:
    """
    Generates y_ref via brute-force per-sample NUDFT (spa.gmx.ForwardOperator, GPU-patched by
    _patch_girf_sim_for_device - the SAME exact encode already used/validated all session by
    spatial_physics_ablation.py's own simulate_all) instead of LinearMRIOperator's segmented
    piecewise-constant-in-r phase approximation.

    Why this exists (the user's own question, not a hypothetical): using the SAME segmented
    approximation on BOTH sides - to synthesize y_ref AND to reconstruct from it - is an inverse
    crime (a named methodological flaw in the inverse-problems literature): the reconstruction is
    then scored against physics it was already built to match exactly, rather than against the
    genuinely-unmodeled continuous-time physics a real scanner would produce. Segmentation exists
    ONLY to make repeated forward/adjoint calls cheap inside CG's iteration loop - that cost
    pressure does not apply to a one-time y_ref generation, so there is no reason to approximate
    there at all. This function is the "no reason to approximate" option: it evaluates every
    phase term's exact closed form at every (voxel, ADC-sample) pair, no binning.

    Reuses ctx's OWN exact phase-term objects (b0_term/concomitant_term/girf_term/gnl_term_*) -
    these were never themselves approximations; SegmentedPhaseTerm.prepare() is what approximates
    them for the NUFFT-based operator. girf_term (_GIRFTrajectoryErrorPhase) is included as an
    ordinary phase term rather than displacing the NUDFT's own k-space grid locations - its own
    docstring establishes these are an EXACT algebraic reformulation of each other (not two
    different models, see linear_operator.py), so this keeps a single consistent "list of phase
    terms" interface rather than needing a second encoding path for GIRF specifically.

    Single-coil only in spa's patched ForwardOperator.forward (see _patch_girf_sim_for_device's
    "coil_get"/"forward": "C = self.coil.get(...)[0]" always takes index 0) - looped here per
    coil instead of patching that further, at the cost of recomputing total_phase() once per coil
    (cheap relative to the O(N*T) NUDFT itself, which dominates regardless - not worth the added
    complexity of caching it across coils for a one-time cost).
    """
    device = ctx["device"]
    T = ctx["T"]
    dt_s = ctx["dt_s"]
    x_true = ctx["x_true"]
    coil_map = ctx["coil_map"]

    k_nominal_t = torch.from_numpy(ctx["k_nominal_raw"]).float().to(device)
    dk_zero_t = torch.zeros(1, k_nominal_t.shape[0], T, device=device)

    phase_terms = []
    if config.b0:
        phase_terms.append(ctx["b0_term"])
    if config.concomitant:
        phase_terms.append(ctx["concomitant_term"])
    if config.gnl:
        phase_terms.append(ctx["gnl_term_actual"] if config.girf else ctx["gnl_term_nominal"])
    if config.girf:
        phase_terms.append(ctx["girf_term"])

    object_term = x_true * ctx["b1plus_map"] if config.b1plus else x_true

    n_coils_actual = coil_map.shape[0] if n_coils is None else min(n_coils, coil_map.shape[0])
    d_per_coil = []
    for c in range(n_coils_actual):
        rho_c = (object_term * coil_map[c]).detach().cpu().numpy().astype(np.complex64)
        phantom = adapter.gmx.SpectralPhantom.single_component(
            torch.from_numpy(rho_c).to(device), t2star_s=1e12, freq_hz=0.0)
        op = adapter.gmx.ForwardOperator(ctx["positions"], k_nominal_t, dk_zero_t,
                                         phase_terms=phase_terms)
        result = op.forward(phantom, dt_s)
        d_per_coil.append(result.d)
        del phantom, op, result
        if device != "cpu":
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    return torch.stack(d_per_coil, dim=0).to(torch.complex128)   # (n_coils, T)


def _dcf_weights(op: LinearMRIOperator) -> torch.Tensor:
    """
    Pipe-Menon density-compensation weights (T,) for op's own nominal trajectory - from
    GriddingNUFFT's own density_weights (the same DCF scripts/spatial_physics_ablation.py already
    uses for its own gridding reconstruction, reused here, not reimplemented).
    """
    coords = op._coords_for_nufft()
    dcf_np = op.nufft.density_weights(coords)
    return torch.from_numpy(dcf_np).to(device=op.device, dtype=torch.float64)   # (T,)


def _dcf_weighted_system(op: LinearMRIOperator, y_ref: torch.Tensor, lam: float):
    """
    The standard non-Cartesian CG-SENSE conditioning trick (Pruessmann et al. 2001): reweight the
    NORMAL EQUATIONS themselves by the density-compensation function D, i.e. solve
    (A^H D A + lambda I) x = A^H D y instead of (A^H A + lambda I) x = A^H y. D is folded into
    BOTH the operator and the right-hand side - this is NOT a nested PCG preconditioner (an
    earlier version of this function wrongly passed A^H(D.A(r)) as cg_solve's `preconditioner=`,
    which expects M^-1(r) to approximate A^-1(r); A^H D A instead approximates A itself, which
    inverts the intended relationship and roughly SQUARES the operator's already-poor
    conditioning instead of flattening it - confirmed empirically: R0_nominal, the one config
    that should be trivial, got WORSE (NRMSE 0.78, unconverged) with that version than plain
    unregularized CG). D targets non-uniform k-space SAMPLING DENSITY directly inside the system
    being solved, which is the textbook form.

    Returns (normal_op, rhs) ready for cg_solve(normal_op, rhs, ...) with no `preconditioner=`.
    """
    dcf = _dcf_weights(op).unsqueeze(0)   # (1, T), broadcasts over coils

    def normal_op(v: torch.Tensor) -> torch.Tensor:
        out = op.adjoint(dcf * op.forward(v))
        if lam != 0.0:
            out = out + lam * v
        return out

    rhs = op.adjoint(dcf * y_ref)
    return normal_op, rhs


def _add_measurement_noise(y: torch.Tensor, sigma_fraction: float = 0.01,
                           seed: int = 0) -> torch.Tensor:
    """
    Complex Gaussian noise on k-space samples - matches Augmentrum's own convention
    (augmentrum.sampling.kspace_sampling's KspaceSampler._add_kspace_noise: real and imaginary
    parts each ~ N(0, sigma), added directly to k), reimplemented standalone here in plain torch
    since that class's noise is tied to its own ops-backend/self.rng instance state, not reusable
    as a bare function on an arbitrary (C,T) tensor.

    Applied ONLY to the data-generating forward pass (y_ref = op_full.forward(x_true)) - the
    reconstruction's own forward model (every op.forward/op.adjoint call inside CG) stays exactly
    deterministic, matching "turn noise on for sampling, off for the recon forward model": the
    reconstruction should not know the noise realization, only see its effect in the data it's
    handed, exactly like a real scanner.

    sigma_fraction: noise sigma as a fraction of y's own RMS magnitude (no real noise figure for
    this synthetic coil array/sequence exists to calibrate against - this is a stand-in, not a
    claimed real scanner noise level).
    """
    rms = torch.sqrt(torch.mean(torch.abs(y) ** 2))
    sigma = sigma_fraction * rms
    gen = torch.Generator(device=y.device).manual_seed(seed)
    real = torch.randn(y.shape, generator=gen, device=y.device, dtype=torch.float64)
    imag = torch.randn(y.shape, generator=gen, device=y.device, dtype=torch.float64)
    return y + sigma * torch.complex(real, imag)


CUMULATIVE_SERIES: List[Tuple[str, PhysicsConfig]] = [
    ("R0_nominal", PhysicsConfig()),
    ("R1_b0", PhysicsConfig(b0=True)),
    ("R2_b0_b1", PhysicsConfig(b0=True, b1plus=True)),
    ("R3_b0_b1_girf", PhysicsConfig(b0=True, b1plus=True, girf=True)),
    ("R4_plus_concomitant", PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True)),
    ("R5_full", PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True)),
]

LEAVE_ONE_OUT: List[Tuple[str, PhysicsConfig]] = [
    ("leaveout_b0", PhysicsConfig(b0=False, b1plus=True, girf=True, concomitant=True, gnl=True)),
    ("leaveout_b1", PhysicsConfig(b0=True, b1plus=False, girf=True, concomitant=True, gnl=True)),
    ("leaveout_girf", PhysicsConfig(b0=True, b1plus=True, girf=False, concomitant=True, gnl=True)),
    ("leaveout_concomitant", PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=False, gnl=True)),
    ("leaveout_gnl", PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=False)),
]


def nrmse(x_hat: torch.Tensor, x_true: torch.Tensor) -> float:
    a, b = x_hat.abs(), x_true.abs()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def _snapshot_callback(snapshot_dir: Path, name: str, im_size: Tuple[int, int], every: int):
    """
    Builds a cg_solve "callback(iteration, x, residual)" that periodically saves the current CG
    image estimate to disk - for inspecting/animating convergence later, not needed for the
    final metrics themselves (those come from the LAST iterate, saved separately as usual).
    Always saves iteration 0 (the starting point) so a convergence montage has a true baseline.
    """
    if every <= 0:
        return None
    out = snapshot_dir / name
    out.mkdir(parents=True, exist_ok=True)

    def _cb(iteration: int, x: torch.Tensor, residual: float):
        if iteration % every != 0:
            return
        # NOT a naive .reshape(*im_size) - x is flattened via RepoAdapter._flatten's
        # ".T.reshape(-1)" convention, so turning it back into a 2D image needs the matching
        # inverse (_unflatten_to_grid: ".reshape(ny,nx).T"), or it silently comes out transposed
        # (invisible for a square image - no shape error, just the wrong orientation).
        img = spa.RepoAdapter._unflatten_to_grid(x.detach().cpu().numpy(), im_size[0], im_size[1])
        np.savez_compressed(out / f"iter_{iteration:04d}.npz", image=img, residual=residual)

    return _cb


def _reconstruct_one(name: str, config: PhysicsConfig, ctx: Dict, op_full: LinearMRIOperator,
                     y_ref: torch.Tensor, x_true: torch.Tensor, max_iter: int, rtol: float,
                     lam: float, outdir: Path, snapshot_every: int,
                     precondition: bool = True) -> Dict:
    t_start = time.time()
    op = _operator_from_context(ctx, config)
    callback = _snapshot_callback(outdir / "intermediate", name, ctx["im_size"], snapshot_every)
    if precondition:
        normal_op, rhs = _dcf_weighted_system(op, y_ref, lam)
    else:
        normal_op, rhs = (lambda v: op.normal(v, lam=lam)), op.adjoint(y_ref)
    # Warm start: rhs IS the density-compensated adjoint ("gridding") reconstruction already
    # (A^H(D.y) when preconditioned) - the textbook CG-SENSE starting point, and free here since
    # it's already computed. Different from the earlier ad hoc DCF-x0 experiment (CG_FITTING_
    # STATUS.md) in one respect: that was tested BEFORE today's DCF-weighted-system/binning fixes,
    # on top of the OLD unweighted operator - not a re-run of something already ruled out.
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=max_iter, rtol=rtol,
                      callback=callback)
    elapsed = time.time() - t_start

    x_hat = result.image
    true_model_residual = float(
        torch.linalg.vector_norm(op_full.forward(x_hat) - y_ref) / torch.linalg.vector_norm(y_ref))
    row = dict(
        reconstruction=name, nrmse=nrmse(x_hat, x_true), true_model_residual=true_model_residual,
        native_final_residual=result.rel_residual_history[-1], iterations=result.n_iter,
        converged=result.converged, runtime_s=elapsed,
    )
    img = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    np.savez_compressed(outdir / f"recon_{name}.npz", image=img)
    print(f"[{name}] nrmse={row['nrmse']:.4f} true_model_residual={true_model_residual:.4f} "
         f"iters={result.n_iter} converged={result.converged} ({elapsed:.1f}s)", flush=True)
    return row


def _worker_run_subset(gpu_id: Optional[int], args_dict: dict, config_items: List[Tuple[str, dict]],
                       n_segments: int, max_iter: int, rtol: float, lam: float, outdir_str: str,
                       snapshot_every: int, precondition: bool = True) -> List[Dict]:
    """
    Runs ONE GPU's assigned subset of reconstructions, in its own process (required for clean
    CUDA context isolation - each worker gets exactly one GPU via CUDA_VISIBLE_DEVICES, set
    BEFORE torch ever touches CUDA in this process). Rebuilds the shared context ONCE per worker
    (not once per config) since it's the same anatomy/trajectory/maps for every config - only
    y_ref/x_true are loaded from disk rather than recomputed, so every worker reconstructs
    against the EXACT SAME reference dataset regardless of which GPU/process generated it.
    """
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Imports deferred until after CUDA_VISIBLE_DEVICES is set, so this process's CUDA context
    # only ever sees its own assigned GPU.
    import spatial_physics_ablation as spa_local
    from augmentrum.reconstruction.linear_operator import LinearMRIOperator as LMO, PhysicsConfig as PC

    outdir = Path(outdir_str)
    # Each worker rebuilds its OWN RepoAdapter/inputs from scratch (independent processes can't
    # share Python objects), and that rebuild writes real files: a .seq sequence file
    # (RepoAdapter.seq_cache_dir) and HCP-derived B0/B1+ NIfTI caches (load_or_prepare_inputs'
    # own use of args.outdir). Pointing every worker at the SAME shared outdir for those writes
    # caused exactly the failure this comment replaces: two workers writing/reading the same
    # .seq path concurrently corrupted one worker's read of it (a pypulseq parse error deep in
    # a totally unrelated-looking TypeError). Give each worker its own private scratch
    # subdirectory for this internal I/O; only the FINAL reconstruction outputs (recon_*.npz,
    # via _reconstruct_one below) go to the real, shared outdir.
    worker_scratch = outdir / "_worker_scratch" / f"gpu{gpu_id if gpu_id is not None else 'cpu'}"
    worker_scratch.mkdir(parents=True, exist_ok=True)
    args_dict_local = dict(args_dict, outdir=str(worker_scratch))
    args_ns = argparse.Namespace(**args_dict_local)
    inputs = spa_local.load_or_prepare_inputs(args_ns)
    device = "cuda" if (gpu_id is not None) else "cpu"
    adapter = spa_local.RepoAdapter(
        Path(args_dict["augmentrum_root"]).resolve() if args_dict.get("augmentrum_root") else None,
        Path(args_dict["girfsim_root"]).resolve() if args_dict.get("girfsim_root") else None,
        outdir=worker_scratch, field_strength_t=args_dict["field_strength_t"], device=device,
        slice_offset_m=args_dict.get("slice_offset_mm", 0.0) / 1000.0,
    )
    ctx = _prepare_context(adapter, inputs)

    gt = np.load(outdir / "ground_truth.npz")
    kr = np.load(outdir / "kspace_reference.npz")
    x_true = torch.from_numpy(gt["x_true"].reshape(-1).astype(np.complex128)).to(ctx["device"])
    y_ref = torch.from_numpy(kr["y_ref"].astype(np.complex128)).to(ctx["device"])

    full_config = PC(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                    n_segments=n_segments)
    op_full = _operator_from_context(ctx, full_config)

    rows = []
    for name, cfg_kwargs in config_items:
        cfg = PC(n_segments=n_segments, **cfg_kwargs)
        rows.append(_reconstruct_one(name, cfg, ctx, op_full, y_ref, x_true, max_iter, rtol, lam,
                                     outdir, snapshot_every, precondition=precondition))
    return rows


def run_experiment(adapter, inputs, n_segments: int, max_iter: int, rtol: float, lam: float,
                   outdir: Path, snapshot_every: int = 0, parallel: bool = False,
                   gpu_ids: Optional[List[int]] = None, args_dict: Optional[dict] = None,
                   only: Optional[List[str]] = None, precondition: bool = True,
                   reference_model: str = "segmented") -> Dict:
    outdir.mkdir(parents=True, exist_ok=True)

    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]

    full_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                n_segments=n_segments)
    t0 = time.time()
    if reference_model == "exact":
        # Avoids the inverse crime of scoring reconstructions (which approximate off-resonance
        # via SegmentedPhaseTerm, for CG-iteration speed) against data generated with that SAME
        # approximation - see _generate_reference_exact's own docstring. This is a one-time cost
        # (not paid per CG iteration), so there is no reason to approximate it.
        y_ref = _generate_reference_exact(adapter, ctx, full_config, n_coils=ctx["coil_map"].shape[0])
        print(f"[reference] y_ref generated with EXACT (brute-force NUDFT) full-physics model in "
             f"{time.time()-t0:.1f}s", flush=True)
    elif reference_model == "segmented":
        y_ref = _operator_from_context(ctx, full_config).forward(x_true)
        print(f"[reference] y_ref generated with SEGMENTED full-physics operator in "
             f"{time.time()-t0:.1f}s (commits an inverse crime against every reconstruction "
             f"below, which uses the same approximation - see --reference-model)", flush=True)
    else:
        raise ValueError(f"unknown reference_model {reference_model!r}, expected 'exact' or "
                         f"'segmented'")
    # The reconstruction operators (op_full used below for true_model_residual, and every
    # per-config operator in _reconstruct_one) still use the fast segmented approximation
    # regardless of reference_model - that approximation is for CG-iteration speed, which is a
    # real cost the reconstruction side actually pays, unlike the one-time reference generation.
    op_full = _operator_from_context(ctx, full_config)
    y_ref = _add_measurement_noise(y_ref)   # noise on the SIMULATED ACQUISITION only - the
                                            # reconstruction's own forward model stays noiseless/
                                            # deterministic, exactly like a real scanner

    # Saved to disk and (if parallel) re-loaded by every worker, rather than each worker
    # recomputing its own copy - guarantees every reconstruction is scored against the EXACT
    # SAME y_ref regardless of which GPU/process ran it (handover section 11), rather than
    # relying on bit-for-bit reproducibility across independent CUDA kernel runs.
    np.savez_compressed(outdir / "ground_truth.npz",
                        x_true=spa.RepoAdapter._unflatten_to_grid(
                            x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"]))
    np.savez_compressed(outdir / "kspace_reference.npz", y_ref=y_ref.detach().cpu().numpy())

    all_configs = CUMULATIVE_SERIES + LEAVE_ONE_OUT
    if only:
        all_configs = [(name, cfg) for name, cfg in all_configs if name in only]
    rows: List[Dict] = []

    if parallel and gpu_ids and len(gpu_ids) > 1:
        print(f"[parallel] distributing {len(all_configs)} reconstructions across GPUs {gpu_ids}",
             flush=True)
        # PhysicsConfig instances aren't needed in the child (rebuilt there from plain kwargs) -
        # pass simple dicts so this stays picklable with the 'spawn' start method, which is what
        # cleanly isolates each worker's CUDA context onto its own assigned GPU.
        config_kwargs = [(name, dict(b0=cfg.b0, b1plus=cfg.b1plus, girf=cfg.girf,
                                     concomitant=cfg.concomitant, gnl=cfg.gnl))
                         for name, cfg in all_configs]
        chunks: List[List[Tuple[str, dict]]] = [[] for _ in gpu_ids]
        for i, item in enumerate(config_kwargs):
            chunks[i % len(gpu_ids)].append(item)

        ctx_mp = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(gpu_ids), mp_context=ctx_mp) as pool:
            futures = [
                pool.submit(_worker_run_subset, gpu_id, args_dict, chunk, n_segments, max_iter,
                           rtol, lam, str(outdir), snapshot_every, precondition)
                for gpu_id, chunk in zip(gpu_ids, chunks) if chunk
            ]
            for fut in futures:
                rows.extend(fut.result())
    else:
        for name, cfg in all_configs:
            rows.append(_reconstruct_one(name, cfg, ctx, op_full, y_ref, x_true, max_iter, rtol,
                                         lam, outdir, snapshot_every, precondition=precondition))

    # Re-order to match the canonical CUMULATIVE_SERIES + LEAVE_ONE_OUT sequence regardless of
    # which order parallel workers finished in.
    order = {name: i for i, (name, _) in enumerate(all_configs)}
    rows.sort(key=lambda r: order[r["reconstruction"]])

    with open(outdir / "metrics.json", "w") as f:
        json.dump(rows, f, indent=2)

    full_row = next((r for r in rows if r["reconstruction"] == "R5_full"), None)
    nominal_row = next((r for r in rows if r["reconstruction"] == "R0_nominal"), None)
    if full_row and nominal_row:
        print(f"\nSummary: R0 (nominal) NRMSE={nominal_row['nrmse']:.4f} vs "
             f"R5 (full) NRMSE={full_row['nrmse']:.4f} "
             f"({'IMPROVEMENT' if full_row['nrmse'] < nominal_row['nrmse'] else 'NO IMPROVEMENT'})")
    return dict(rows=rows, ctx=ctx)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--augmentrum-root", type=str, default=None)
    p.add_argument("--girfsim-root", type=str, default=None)
    p.add_argument("--outdir", type=str, default="outputs/ismrm_cg_recon")
    p.add_argument("--matrix", type=int, default=32)
    p.add_argument("--fov-mm", type=float, default=220.0)
    p.add_argument("--field-strength-t", type=float, default=3.0)
    p.add_argument("--n-segments", type=int, default=8)
    p.add_argument("--cg-max-iter", type=int, default=30)
    p.add_argument("--cg-rtol", type=float, default=1e-5)
    p.add_argument("--cg-lambda", type=float, default=0.02,
                   help="Tikhonov regularization strength. Unregularized CG (near-zero lambda) "
                        "is NOT standard practice for non-Cartesian/field-corrected CG-SENSE - it "
                        "is also what produced the semi-convergence (NRMSE improves then "
                        "degrades) seen in several leave-one-out configs. 0.02 is the best value "
                        "found in an earlier single-coil-era sweep (see CG_FITTING_STATUS.md) and "
                        "is a reasonable starting default, but has NOT been re-validated since "
                        "the slice-consistency fix or the DCF preconditioner added here - treat it "
                        "as a default to refine (e.g. via the discrepancy principle), not a final "
                        "answer.")
    p.add_argument("--no-precondition", dest="precondition", action="store_false",
                   help="Disable the DCF (density-compensation) k-space preconditioner - the "
                        "standard non-Cartesian CG-SENSE preconditioner (Pruessmann et al. 2001), "
                        "on by default. Use this flag to A/B against unpreconditioned CG.")
    p.set_defaults(precondition=True)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--synthetic-b0-hz", type=float, default=90.0)
    p.add_argument("--anatomy", type=str, default=None)
    p.add_argument("--anatomy-source", choices=["shepp_logan", "brainweb", "hcp"], default="shepp_logan")
    p.add_argument("--hcp-slice-offset-vox", type=int, default=0)
    p.add_argument("--brainweb-subject", type=int, default=4)
    p.add_argument("--b0-map", type=str, default="auto")
    p.add_argument("--b1-map", type=str, default="auto")
    p.add_argument("--rotate90-ccw", type=int, default=1,
                   help="Default 1, not 0: matches scripts/spatial_physics_ablation.py's own "
                        "established display convention (the ablation figures all session use "
                        "--rotate90-ccw 1). Every orchestration script in scripts/ismrm/ calls "
                        "this module's parse_args() without overriding this flag, so changing "
                        "the default here fixes all of them at once - this was previously fixed "
                        "manually, after the fact, on already-saved files; it should not need to "
                        "be again.")
    p.add_argument("--slice-offset-mm", type=float, default=30.0,
                   help="Off-isocenter slice position (mm) - matches the ablation figure's own "
                        "default. At 0mm (isocenter) the concomitant-field term is analytically "
                        "EXACTLY zero for this in-plane-only trajectory, not just small, which "
                        "misrepresents real 3T scanning. 30mm gives a genuinely small-but-nonzero "
                        "concomitant effect consistent with real off-center slices at 3T.")
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="Save an intermediate CG image estimate every N iterations (to "
                        "<outdir>/intermediate/<reconstruction>/iter_NNNN.npz), for inspecting "
                        "or animating convergence. 0 (default) disables snapshotting.")
    p.add_argument("--parallel", action="store_true",
                   help="Distribute the 11 independent reconstructions (6 cumulative + 5 "
                        "leave-one-out) across multiple GPUs, one worker process per GPU - CG "
                        "itself is sequential and gains nothing from this, but the "
                        "reconstructions are fully independent of each other. y_ref/x_true are "
                        "generated once and loaded from disk by every worker so all "
                        "reconstructions are scored against an identical reference regardless of "
                        "which GPU ran them.")
    p.add_argument("--gpus", type=str, default=None,
                   help="Comma-separated GPU ids to use with --parallel (e.g. '0,1'). Defaults "
                        "to all visible CUDA devices (torch.cuda.device_count()).")
    p.add_argument("--reference-model", choices=["exact", "segmented"], default="segmented",
                   help="How y_ref (the simulated acquisition every reconstruction is scored "
                        "against) is generated. 'segmented' (default - NOT yet 'exact', despite "
                        "the inverse-crime argument for preferring it - see below) uses "
                        "LinearMRIOperator's own SegmentedPhaseTerm approximation, the same one "
                        "every reconstruction uses - an inverse crime (see "
                        "_generate_reference_exact's docstring), but at least internally "
                        "consistent/validated. 'exact' uses a brute-force per-sample NUDFT "
                        "(spa.gmx.ForwardOperator) with every phase term evaluated at its exact "
                        "closed form - NOT YET TRUSTWORTHY: a 2026-11-02 smoke test found it "
                        "does not numerically agree with the segmented/GriddingNUFFT-based "
                        "encode even in the trivial no-physics case (a confirmed ~osf*nx FFT-"
                        "normalization scalar, PLUS an unresolved k-space-position-dependent "
                        "phase discrepancy that persists after removing that scalar - image-"
                        "domain NRMSE stays ~0.93-1.0, i.e. uncorrelated). Do not use 'exact' "
                        "until that calibration gap is root-caused and a smoke test like the "
                        "no-physics case above passes near machine precision.")
    p.add_argument("--only", type=str, default=None,
                   help="Comma-separated subset of reconstruction names to run (e.g. "
                        "'R0_nominal,R5_full'), skipping the rest of the usual 11. For "
                        "figure-asset regeneration, not for the full ablation/leave-one-out study.")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    outdir = Path(args.outdir)

    inputs = spa.load_or_prepare_inputs(args)
    outdir.mkdir(parents=True, exist_ok=True)
    spa.save_inputs(inputs, outdir)   # anatomy/mask/b0_hz/b1_rel - needed by
                                      # visualize_reconstructions.py, previously never saved here
    adapter = spa.RepoAdapter(
        Path(args.augmentrum_root).resolve() if args.augmentrum_root else None,
        Path(args.girfsim_root).resolve() if args.girfsim_root else None,
        outdir=outdir, field_strength_t=args.field_strength_t, device=args.device,
        slice_offset_m=args.slice_offset_mm / 1000.0,
    )

    gpu_ids = None
    if args.parallel:
        if args.gpus:
            gpu_ids = [int(g) for g in args.gpus.split(",")]
        elif torch.cuda.is_available():
            gpu_ids = list(range(torch.cuda.device_count()))
        if not gpu_ids or len(gpu_ids) < 2:
            print("--parallel requested but fewer than 2 GPUs are available/specified; "
                 "running sequentially instead.", flush=True)
            gpu_ids = None

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    run_experiment(adapter, inputs, n_segments=args.n_segments, max_iter=args.cg_max_iter,
                  rtol=args.cg_rtol, lam=args.cg_lambda, outdir=outdir,
                  snapshot_every=args.snapshot_every, parallel=bool(gpu_ids), gpu_ids=gpu_ids,
                  args_dict=vars(args), only=only, precondition=args.precondition,
                  reference_model=args.reference_model)


if __name__ == "__main__":
    main()
