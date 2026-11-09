#!/usr/bin/env python3
"""
First actual RECONSTRUCTION using MinMaxTimeSegmentedPhaseTerm (the min-max time-segmented
off-resonance model, validated in isolation via compare_minmax_time_segmentation.py's phase-
approximation error metric) - not just an error-metric validation this time.

Scoped to ONE reconstruction (the full-physics/R5-equivalent case: B0+B1++concomitant+GNL+GIRF),
compared directly against the existing R5_full result from
outputs/ismrm_cg_recon_matrix128_retuned/metrics.json (nrmse=0.3614, lambda=0.1, 17 iterations) -
NOT the full 11-config ablation, which would need this wired generically into PhysicsConfig/
LinearMRIOperator (a separate, larger task).

y_ref is generated via the EXISTING, validated SEGMENTED (frequency/severity) operator - same
reference every other reconstruction in this project's ablation studies uses - so this stays an
apples-to-apples comparison against R5_full rather than also changing the reference model.

Forward/adjoint: for shot s, segment l, the full-FOV phase screen exp(i*phi_screens_full[:,s,l])
multiplies the (coil-weighted) image, NUFFT runs over ONLY that shot's own k-space samples (NOT
the full trajectory - see MinMaxTimeSegmentedPhaseTerm's own per-shot coefficient design), and the
output is weighted by that shot/segment's fitted interpolation coefficient before accumulating -
n_shots*L total NUFFT calls each way, a real Python loop (no batched heterogeneous-trajectory
NUFFT call exists in this codebase - see CG_FITTING_STATUS.md's own note on this).

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/reconstruct_minmax_timeseg.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import (  # noqa: E402
    _prepare_context, _operator_from_context, nrmse, parse_args,
)
from augmentrum.reconstruction.linear_operator import PhysicsConfig, _SumPhaseTerms  # noqa: E402
from augmentrum.reconstruction.time_segmented_phase import MinMaxTimeSegmentedPhaseTerm  # noqa: E402
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402

OUTDIR = Path("outputs/ismrm_minmax_timeseg_recon")
L_PER_SHOT = 32
CG_LAMBDA = 0.1          # matches the retuned pipeline's own chosen lambda, for a fair comparison
CG_MAX_ITER = 150
CG_RTOL = 1e-5


def minmax_forward(x, mm, coil_map, b1plus_map, nufft, coords_nominal, n_shots, samples_per_shot,
                   n_coils, im_size, device):
    x_mod = b1plus_map.unsqueeze(0) * coil_map * x.unsqueeze(0)   # (C,N), complex128
    T = n_shots * samples_per_shot
    d = torch.zeros(n_coils, T, dtype=torch.complex128, device=device)
    for s in range(n_shots):
        lo, hi = s * samples_per_shot, (s + 1) * samples_per_shot
        coords_s = coords_nominal[lo:hi]
        for l in range(mm.n_segments_per_shot):
            screen = torch.exp(1j * mm.phi_screens_full[:, s, l])   # (N,), complex128
            x_l = (x_mod * screen.unsqueeze(0)).reshape(n_coils, *im_size)
            d_l = nufft.forward(x_l, coords_s)                                          # (C, samples_per_shot)
            d[:, lo:hi] += mm.coeffs[s, l, :].unsqueeze(0) * d_l
    return d


def minmax_adjoint(d, mm, coil_map, b1plus_map, nufft, coords_nominal, n_shots, samples_per_shot,
                   n_coils, im_size, n, device):
    if d.ndim == 1:
        d = d.unsqueeze(0)
    x_c = torch.zeros(n_coils, n, dtype=torch.complex128, device=device)
    for s in range(n_shots):
        lo, hi = s * samples_per_shot, (s + 1) * samples_per_shot
        coords_s = coords_nominal[lo:hi]
        d_s = d[:, lo:hi]
        for l in range(mm.n_segments_per_shot):
            d_l = torch.conj(mm.coeffs[s, l, :]).unsqueeze(0) * d_s                      # (C, samples_per_shot)
            grid_l = nufft.adjoint(d_l, coords_s)                                        # (C, *im_size)
            x_l = grid_l.reshape(n_coils, -1)
            screen = torch.exp(-1j * mm.phi_screens_full[:, s, l])                       # (N,), complex128
            x_c += screen.unsqueeze(0) * x_l
    return (torch.conj(b1plus_map).unsqueeze(0) * torch.conj(coil_map) * x_c).sum(dim=0)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["x", "--outdir", "outputs/ismrm_cg_recon_matrix128", "--matrix", "128",
               "--field-strength-t", "3.0", "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    adapter = spa.RepoAdapter(None, None, outdir=OUTDIR, field_strength_t=3.0, device="cuda",
                              slice_offset_m=0.03)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]
    n_shots = ctx["n_shots"]
    T = ctx["T"]
    samples_per_shot = T // n_shots
    dt_s = ctx["dt_s"]
    n_coils = ctx["coil_map"].shape[0]
    device = ctx["device"]
    im_size = ctx["im_size"]
    n = ctx["nx"] * ctx["ny"]
    mask = torch.from_numpy(inputs.mask.astype("float32")).reshape(-1)

    full_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                n_segments=32)
    # y_ref: EXISTING validated segmented operator (same reference every other reconstruction in
    # this project's ablation uses) - keeps this an apples-to-apples comparison against R5_full.
    op_full = _operator_from_context(ctx, full_config)
    y_ref = op_full.forward(x_true)
    print(f"y_ref generated (segmented reference, matches R5_full's own)", flush=True)

    combined_term = _SumPhaseTerms([
        ctx["b0_term"], ctx["concomitant_term"], ctx["gnl_term_actual"], ctx["girf_term"],
    ])
    t0 = time.time()
    phi_full_cpu = combined_term.phase(ctx["positions"].cpu(), ctx["t_axis"].cpu())
    mm = MinMaxTimeSegmentedPhaseTerm(n_segments_per_shot=L_PER_SHOT, n_training_voxels=300).prepare(
        combined_term, ctx["positions"], ctx["t_axis"], n_shots, samples_per_shot, dt_s,
        mask=mask, phi_full_cpu=phi_full_cpu)
    print(f"min-max coefficients fitted in {time.time()-t0:.1f}s "
         f"(L={L_PER_SHOT} segments/shot, {n_shots*L_PER_SHOT} total)", flush=True)

    coords_nominal = ctx["coords_nominal"]
    coil_map, b1plus_map = ctx["coil_map"], ctx["b1plus_map"]
    nufft = ctx["nufft"]

    def mm_normal_op(v):
        d = minmax_forward(v, mm, coil_map, b1plus_map, nufft, coords_nominal, n_shots,
                           samples_per_shot, n_coils, im_size, device)
        dcf = torch.from_numpy(nufft.density_weights(coords_nominal)).to(
            device=device, dtype=torch.float64).unsqueeze(0)
        back = minmax_adjoint(dcf * d, mm, coil_map, b1plus_map, nufft, coords_nominal, n_shots,
                              samples_per_shot, n_coils, im_size, n, device)
        return back + CG_LAMBDA * v

    dcf = torch.from_numpy(nufft.density_weights(coords_nominal)).to(
        device=device, dtype=torch.float64).unsqueeze(0)
    t0 = time.time()
    rhs = minmax_adjoint(dcf * y_ref, mm, coil_map, b1plus_map, nufft, coords_nominal, n_shots,
                         samples_per_shot, n_coils, im_size, n, device)
    print(f"rhs (one adjoint pass) computed in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    result = cg_solve(mm_normal_op, rhs, x0=rhs.clone(), max_iter=CG_MAX_ITER, rtol=CG_RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    recon_nrmse = nrmse(x_hat, x_true)
    print(f"\n=== min-max time-segmented reconstruction ===", flush=True)
    print(f"nrmse={recon_nrmse:.4f} iterations={result.n_iter} converged={result.converged} "
         f"runtime={elapsed:.1f}s", flush=True)

    # NO extra rotation here - _unflatten_to_grid alone matches the established convention
    # (overnight_full_rerun.py's run_one()/ground_truth.npz save), since orientation is already
    # baked in upstream via load_or_prepare_inputs' own --rotate90-ccw. An earlier version of this
    # script added a redundant extra rotation here, which misaligned the saved image by 90 deg
    # relative to ground_truth.npz/recon_R5_full.npz (caught via a visibly doubled/offset ring in
    # the comparison plot - the NRMSE/true_model_residual numbers above were NOT affected, since
    # both are computed on the flat x_hat vector before this save step).
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    np.savez_compressed(OUTDIR / "recon_minmax_timeseg.npz", image=image)
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(dict(nrmse=recon_nrmse, iterations=result.n_iter, converged=result.converged,
                      runtime_s=elapsed, L_per_shot=L_PER_SHOT, cg_lambda=CG_LAMBDA), f, indent=2)

    r5_path = Path("outputs/ismrm_cg_recon_matrix128_retuned/metrics.json")
    if r5_path.exists():
        rows = json.loads(r5_path.read_text())
        r5 = next((r for r in rows if r["reconstruction"] == "R5_full"), None)
        if r5:
            print(f"\nR5_full (frequency-segmented, existing): nrmse={r5['nrmse']:.4f} "
                 f"iters={r5['iterations']}")
            print(f"min-max time-segmented (this run):        nrmse={recon_nrmse:.4f} "
                 f"iters={result.n_iter}")


if __name__ == "__main__":
    main()
