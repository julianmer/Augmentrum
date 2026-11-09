#!/usr/bin/env python3
"""
Unattended overnight run: (1) a cg-lambda sweep against a representative subset of configs to
re-tune regularization for the NEW DCF-weighted system (the old lam=0.02 was tuned for the
unweighted A^H A and is known-stale now - see CG_FITTING_STATUS.md's 2026-11-01 update), (2) the
full 11-reconstruction ablation (6 cumulative + 5 leave-one-out) at the chosen lambda, with
uniform binning + the validated n_segments + the DCF-weighted system all enabled, (3) visualization
export for every reconstruction. No internet access or interactive input needed anywhere in this
script - everything reads from local caches already on disk.

Lambda selection rule (deterministic, no judgment call needed at run time): the lambda that
MINIMIZES THE WORST (maximum) NRMSE across the representative subset - a minimax criterion that
directly targets "nothing blows up" while still implicitly penalizing over-regularizing the easy
configs (over-regularizing R0_nominal would make ITS nrmse the max).

Run with the python3.13 conda env, e.g. under nohup so it survives a closed terminal:
  nohup /home/johnlamaster/miniconda3/envs/python3.13/bin/python \
      scripts/ismrm/overnight_full_rerun.py > overnight_run.log 2>&1 &
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import (  # noqa: E402
    _prepare_context, _operator_from_context, _dcf_weighted_system, _add_measurement_noise, nrmse,
    CUMULATIVE_SERIES, LEAVE_ONE_OUT, parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_cg_recon_matrix128_retuned")
LAMBDA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
# Representative subset for the sweep: trivial baseline, the worst historical case, the
# second-worst (also B0-without-GIRF-family), and the best case - covers the full range of
# conditioning this pipeline has shown without paying for all 11 configs x 9 lambdas.
SWEEP_CONFIGS = ["R0_nominal", "R1_b0", "leaveout_girf", "R5_full"]
MAX_ITER = 150
RTOL = 1e-5


def _all_configs_by_name():
    return dict(CUMULATIVE_SERIES + LEAVE_ONE_OUT)


def run_one(ctx, op_full, y_ref, x_true, config, lam, max_iter=MAX_ITER, rtol=RTOL):
    op = _operator_from_context(ctx, config)
    normal_op, rhs = _dcf_weighted_system(op, y_ref, lam)
    t0 = time.time()
    # Warm start: rhs is already the density-compensated adjoint reconstruction - the standard
    # CG-SENSE starting point, free here since it's already computed (see
    # figure_physics_informed_cg.py's _reconstruct_one for the same choice/rationale).
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=max_iter, rtol=rtol)
    elapsed = time.time() - t0
    x_hat = result.image
    true_model_residual = float(
        torch.linalg.vector_norm(op_full.forward(x_hat) - y_ref) / torch.linalg.vector_norm(y_ref))
    # NOT a naive .reshape(*ctx["im_size"]) - see figure_physics_informed_cg.py's
    # _snapshot_callback comment: x_hat is flattened via RepoAdapter._flatten's ".T.reshape(-1)"
    # convention and needs the matching _unflatten_to_grid inverse, or it silently comes out
    # transposed (invisible for a square image).
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    return dict(nrmse=nrmse(x_hat, x_true), true_model_residual=true_model_residual,
               iterations=result.n_iter, converged=result.converged, runtime_s=elapsed,
               image=image)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    log = []

    def _log(msg):
        print(msg, flush=True)
        log.append(msg)

    _log(f"=== overnight_full_rerun started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")

    sys.argv = ["x", "--outdir", str(OUTDIR), "--matrix", "128", "--field-strength-t", "3.0",
               "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    spa.save_inputs(inputs, OUTDIR)
    adapter = spa.RepoAdapter(None, None, outdir=OUTDIR, field_strength_t=3.0, device="cuda",
                              slice_offset_m=0.03)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]

    # n_segments: uses PhysicsConfig's own default (validated via find_n_segments.py and cached
    # there - see CG_FITTING_STATUS.md). NOT re-derived here every run, per the user's own
    # instruction that this should be a one-time-per-subject cost, not a per-run cost.
    n_segments = PhysicsConfig().n_segments
    _log(f"n_segments (cached default) = {n_segments}, binning = {PhysicsConfig().binning}")

    full_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                n_segments=n_segments)
    t0 = time.time()
    op_full = _operator_from_context(ctx, full_config)
    y_ref = op_full.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)   # simulated acquisition only, not the recon forward model
    _log(f"[reference] y_ref generated in {time.time()-t0:.1f}s")
    np.savez_compressed(OUTDIR / "ground_truth.npz",
                        x_true=spa.RepoAdapter._unflatten_to_grid(
                            x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"]))
    np.savez_compressed(OUTDIR / "kspace_reference.npz", y_ref=y_ref.detach().cpu().numpy())

    # ---------------- Phase 1: lambda sweep ----------------
    all_configs = _all_configs_by_name()
    sweep_rows = []
    for lam in LAMBDA_GRID:
        row = {"lambda": lam}
        for name in SWEEP_CONFIGS:
            cfg = PhysicsConfig(n_segments=n_segments, **{
                f: getattr(all_configs[name], f)
                for f in ("b0", "b1plus", "girf", "concomitant", "gnl")
            })
            res = run_one(ctx, op_full, y_ref, x_true, cfg, lam)
            row[name] = res["nrmse"]
            _log(f"[sweep] lambda={lam:.4g} {name}: nrmse={res['nrmse']:.4f} "
                f"iters={res['iterations']} converged={res['converged']} "
                f"({res['runtime_s']:.1f}s)")
        row["max_nrmse"] = max(row[n] for n in SWEEP_CONFIGS)
        sweep_rows.append(row)

    with open(OUTDIR / "lambda_sweep.json", "w") as f:
        json.dump(sweep_rows, f, indent=2)

    best = min(sweep_rows, key=lambda r: r["max_nrmse"])
    chosen_lambda = best["lambda"]
    _log(f"[sweep] chosen lambda = {chosen_lambda:.4g} (minimizes worst-case NRMSE across "
        f"{SWEEP_CONFIGS}: max_nrmse={best['max_nrmse']:.4f})")

    # ---------------- Phase 2: full ablation at the chosen lambda ----------------
    rows = []
    for name, cfg_template in CUMULATIVE_SERIES + LEAVE_ONE_OUT:
        cfg = PhysicsConfig(n_segments=n_segments, **{
            f: getattr(cfg_template, f) for f in ("b0", "b1plus", "girf", "concomitant", "gnl")
        })
        res = run_one(ctx, op_full, y_ref, x_true, cfg, chosen_lambda)
        np.savez_compressed(OUTDIR / f"recon_{name}.npz", image=res["image"])
        row = {"reconstruction": name, "nrmse": res["nrmse"],
              "true_model_residual": res["true_model_residual"], "iterations": res["iterations"],
              "converged": res["converged"], "runtime_s": res["runtime_s"]}
        rows.append(row)
        _log(f"[full] {name}: nrmse={res['nrmse']:.4f} iters={res['iterations']} "
            f"converged={res['converged']} ({res['runtime_s']:.1f}s)")

    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open(OUTDIR / "chosen_lambda.json", "w") as f:
        json.dump({"chosen_lambda": chosen_lambda, "n_segments": n_segments,
                  "binning": PhysicsConfig().binning, "sweep_configs": SWEEP_CONFIGS}, f, indent=2)

    # ---------------- Phase 3: visualizations ----------------
    _log("[viz] generating comparison panels")
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "visualize_reconstructions.py"),
                   "--outdir", str(OUTDIR)], check=False)

    with open(OUTDIR / "overnight_run.log", "w") as f:
        f.write("\n".join(log) + "\n")

    _log(f"=== overnight_full_rerun finished {time.strftime('%Y-%m-%d %H:%M:%S')} ===")


if __name__ == "__main__":
    main()
