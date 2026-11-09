#!/usr/bin/env python3
"""
One-off: R5_full at matrix=128 with a Nyquist-sampled (not ~2x-accelerated) trajectory, to check
whether the acquisition-level undersampling found this session is actually driving the elevated
NRMSE floor. n_shots for ~1.0x sampling at matrix=128: n_shots = pi*matrix (derived from the
azimuthal-gap-at-kmax Nyquist criterion, FOV cancels out) = pi*128 = 402.1 -> 402.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/check_fully_sampled_r5.py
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
    _prepare_context, _operator_from_context, _dcf_weighted_system, nrmse, parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_cg_recon_matrix128_fullsampled")
N_SHOTS_NYQUIST = 402   # ceil(pi * 128)
LAMBDA = 0.1            # same as last night's chosen value, for direct comparability
N_SEGMENTS = 32


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["x", "--outdir", str(OUTDIR), "--matrix", "128", "--field-strength-t", "3.0",
               "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    spa.save_inputs(inputs, OUTDIR)
    adapter = spa.RepoAdapter(None, None, outdir=OUTDIR, field_strength_t=3.0, device="cuda",
                              slice_offset_m=0.03, n_shots=N_SHOTS_NYQUIST)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]
    print(f"n_shots={N_SHOTS_NYQUIST}, T={ctx['T']}", flush=True)

    full_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                n_segments=N_SEGMENTS)
    t0 = time.time()
    op_full = _operator_from_context(ctx, full_config)
    y_ref = op_full.forward(x_true)
    print(f"[reference] y_ref generated in {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(OUTDIR / "ground_truth.npz",
                        x_true=spa.RepoAdapter._unflatten_to_grid(
                            x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"]))
    np.savez_compressed(OUTDIR / "kspace_reference.npz", y_ref=y_ref.detach().cpu().numpy())

    t0 = time.time()
    normal_op, rhs = _dcf_weighted_system(op_full, y_ref, LAMBDA)
    result = cg_solve(normal_op, rhs, max_iter=150, rtol=1e-5)
    elapsed = time.time() - t0
    x_hat = result.image
    true_model_residual = float(
        torch.linalg.vector_norm(op_full.forward(x_hat) - y_ref) / torch.linalg.vector_norm(y_ref))
    row = dict(reconstruction="R5_full", nrmse=nrmse(x_hat, x_true),
              true_model_residual=true_model_residual, iterations=result.n_iter,
              converged=result.converged, runtime_s=elapsed, n_shots=N_SHOTS_NYQUIST,
              lam=LAMBDA, n_segments=N_SEGMENTS)
    print(f"[R5_full @ Nyquist sampling] nrmse={row['nrmse']:.4f} "
         f"true_model_residual={true_model_residual:.4f} iters={result.n_iter} "
         f"converged={result.converged} ({elapsed:.1f}s)", flush=True)

    img = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    np.savez_compressed(OUTDIR / "recon_R5_full.npz", image=img)
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump([row], f, indent=2)

    import subprocess
    subprocess.run([sys.executable,
                   str(Path(__file__).resolve().parent / "visualize_reconstructions.py"),
                   "--outdir", str(OUTDIR)], check=False)


if __name__ == "__main__":
    main()
