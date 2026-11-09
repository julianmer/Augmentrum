#!/usr/bin/env python3
"""
Isolates whether the SEGMENTED forward/adjoint code path (summing masked partial NUFFTs over
n_segments bins) has its own incidental effect on CG conditioning, independent of the PHYSICS the
segments represent. R0_nominal (no active phase terms) takes LinearMRIOperator's "segmented is
None" fast path (one plain NUFFT call); every other config with any phase term active goes through
the segmented sum-of-masked-partial-NUFFTs loop instead - two structurally different code paths,
not just "physics on vs off".

Test: build an operator with config.b0=True (forcing the segmented path, same n_segments=32 as
everywhere else) but attach a phase term that returns EXACTLY ZERO everywhere
(_ZeroPhase.phase() -> all zeros) - so exp(i*0)=1 identically, meaning this operator is
PHYSICALLY/mathematically IDENTICAL to real R0_nominal (segmented=None) at every point. Any
difference in CG behavior between "R0_forced_segmented" and real "R0_nominal" across the SAME
lambda grid must come from the code path itself, not from any actual physics difference.

Also varies n_segments (1, 8, 32) on the forced-segmented path alone, to separate "does going
through the segmented loop at all matter" from "does segment COUNT specifically matter" - relevant
context for the adaptive/min-max binning work this test runs alongside: if segment count itself
has a path-only effect, comparing binning SCHEMES must hold segment count fixed, not just compare
whichever count each scheme happens to need.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/check_segmented_path_effect.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import (  # noqa: E402
    _prepare_context, _operator_from_context, _dcf_weighted_system, _add_measurement_noise,
    nrmse, parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import LinearMRIOperator, PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_check_segmented_path")
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
MAX_ITER = 150
RTOL = 1e-5


class _ZeroPhase:
    """phase(positions, t) -> all zeros - forces the segmented code path to run (config.b0=True)
    while being PHYSICALLY a no-op (exp(i*0)=1 everywhere), identical to real R0_nominal's actual
    physics content."""
    name = "zero"

    def phase(self, positions, t):
        device = positions.device if hasattr(positions, "device") else "cpu"
        return torch.zeros(positions.shape[0], t.numel(), dtype=torch.float64, device=device)


def _solve(op, op_full, y_ref, x_true, lam):
    normal_op, rhs = _dcf_weighted_system(op, y_ref, lam)
    t0 = time.time()
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=MAX_ITER, rtol=RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    tmr = float(torch.linalg.vector_norm(op_full.forward(x_hat) - y_ref)
               / torch.linalg.vector_norm(y_ref))
    return dict(nrmse=nrmse(x_hat, x_true), true_model_residual=tmr, iterations=result.n_iter,
               converged=result.converged, runtime_s=elapsed)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["x", "--outdir", str(OUTDIR), "--matrix", "128", "--field-strength-t", "3.0",
               "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    adapter = spa.RepoAdapter(None, None, outdir=OUTDIR, field_strength_t=3.0, device="cuda",
                              slice_offset_m=0.03)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]

    full_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                n_segments=32)
    op_full = _operator_from_context(ctx, full_config)
    y_ref = op_full.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)
    print(f"y_ref ready, shape={tuple(y_ref.shape)}", flush=True)

    print(f"\n{'lambda':>8} | {'R0_nominal (segmented=None)':>28} | "
         f"{'forced-segmented, n=32':>24} | {'forced-segmented, n=8':>22} | "
         f"{'forced-segmented, n=1':>22}")
    print("-" * 115)
    for lam in LAMBDA_GRID:
        # Real R0_nominal: segmented is None (fast path, one plain NUFFT call)
        op_real = _operator_from_context(ctx, PhysicsConfig(n_segments=32))
        r_real = _solve(op_real, op_full, y_ref, x_true, lam)

        row = [f"{lam:>8.4g}", f"nrmse={r_real['nrmse']:.4f} it={r_real['iterations']:>3}"]
        for n_seg in (32, 8, 1):
            op_forced = LinearMRIOperator(
                positions=ctx["positions"], t=ctx["t_axis"], k_nominal=ctx["coords_nominal"],
                gridding_nufft=ctx["nufft"], im_size=ctx["im_size"], coil_map=ctx["coil_map"],
                b0_term=_ZeroPhase(), config=PhysicsConfig(b0=True, n_segments=n_seg),
            ).prepare()
            r_forced = _solve(op_forced, op_full, y_ref, x_true, lam)
            row.append(f"nrmse={r_forced['nrmse']:.4f} it={r_forced['iterations']:>3}")
        print(" | ".join(row), flush=True)


if __name__ == "__main__":
    main()
