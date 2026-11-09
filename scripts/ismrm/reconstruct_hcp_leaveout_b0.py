#!/usr/bin/env python3
"""
HCP-subject trial: real HCP anatomy/B0/B1+ data (--anatomy-source hcp - subject 105923's own T1w,
rigid-registered onto the grid its own real field map already uses; B1+ from subject 100408 - see
spatial_physics_ablation.py's _derive_hcp_*_map docstrings).

Deliberately ASYMMETRIC physics between data generation and reconstruction, per explicit
instruction: the GENERATION operator (used to build y_ref) excludes B0 (gen_config.b0=False) -
no separate synthetic B0 phase is injected into the simulated acquisition - while the
RECONSTRUCTION operator (used inside CG) includes B0 (recon_config.b0=True), using the subject's
real per-voxel field map. This tests whether the reconstruction's B0-correction machinery causes
any harm (over-correction, introduced artifacts) when applied to data that was never given a
separately-injected B0 artifact in the first place - a robustness/false-positive check, distinct
from the usual "does B0 correction help when B0 actually needs correcting" question. Everything
else (B1+, concomitant, GNL, GIRF) is identical between the two operators.

Reconstructs at two sampling levels on this same real anatomy: Nyquist-ish fully sampled
(n_shots=402, same derivation as check_fully_sampled_r5.py: ceil(pi*matrix)) and the project's
standard ~2x-accelerated default (n_shots=200).

NRMSE and NCE (noncentral chi error) are reused from spatial_physics_ablation.py's own
nrmse()/nce()/estimate_background_sigma() - not reimplemented - and reported in the final
comparison PNG, which also includes a log-scale error row (on top of the usual linear one) so
skull-boundary error (always the largest in magnitude) doesn't visually swamp the much smaller,
often more clinically relevant brain-interior error.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/reconstruct_hcp_leaveout_b0.py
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
    _prepare_context, _operator_from_context, _dcf_weighted_system, _add_measurement_noise,
    parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_hcp_b0recon_no_b0sim")
N_SHOTS_FULL = 402   # ceil(pi * 128), same derivation as check_fully_sampled_r5.py
N_SHOTS_AF2 = 200    # this project's standard ~2x-accelerated default
LAMBDA = 0.1
N_SEGMENTS = 32
MAX_ITER = 150
RTOL = 1e-5


def run_condition(name, n_shots_override, inputs, args):
    outdir = OUTDIR / name
    outdir.mkdir(parents=True, exist_ok=True)
    adapter = spa.RepoAdapter(None, None, outdir=outdir, field_strength_t=args.field_strength_t,
                              device="cuda", slice_offset_m=args.slice_offset_mm / 1000.0,
                              n_shots=n_shots_override)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]

    # GENERATION operator: no B0 phase injected - only B1++concomitant+GNL+GIRF simulate the
    # acquisition. RECONSTRUCTION operator: B0 included, using the subject's real field map - see
    # module docstring for why these are deliberately different, not a mistake.
    gen_config = PhysicsConfig(b0=False, b1plus=True, girf=True, concomitant=True, gnl=True,
                               n_segments=N_SEGMENTS)
    recon_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=True, gnl=True,
                                 n_segments=N_SEGMENTS)
    op_gen = _operator_from_context(ctx, gen_config)
    op_recon = _operator_from_context(ctx, recon_config)
    t0 = time.time()
    y_ref = op_gen.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)
    print(f"[{name}] y_ref generated (no B0) in {time.time()-t0:.1f}s (n_shots={ctx['n_shots']})",
         flush=True)

    normal_op, rhs = _dcf_weighted_system(op_recon, y_ref, LAMBDA)
    t0 = time.time()
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=MAX_ITER, rtol=RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    gt_image = spa.RepoAdapter._unflatten_to_grid(x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    print(f"[{name}] iters={result.n_iter} converged={result.converged} ({elapsed:.1f}s)", flush=True)
    return dict(image=image, gt_image=gt_image, iterations=result.n_iter,
               converged=result.converged, runtime_s=elapsed, n_shots=ctx["n_shots"])


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["x", "--outdir", str(OUTDIR), "--matrix", "128", "--field-strength-t", "3.0",
               "--anatomy-source", "hcp", "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    mask = inputs.mask

    results = {}
    for name, n_shots in [("fullsampled", N_SHOTS_FULL), ("af2", N_SHOTS_AF2)]:
        results[name] = run_condition(name, n_shots, inputs, args)

    gt_image = results["fullsampled"]["gt_image"]   # same real anatomy for both conditions
    # sigma from the fully-sampled (least-artifact) reconstruction's own background, same
    # intent as spatial_physics_ablation.py's own estimate_background_sigma usage against its
    # "ideal" condition - the best achievable stand-in for a clean noise-floor estimate.
    sigma = spa.estimate_background_sigma(results["fullsampled"]["image"], mask)
    for name, r in results.items():
        r["nrmse"] = spa.nrmse(gt_image, r["image"])
        r["nce"] = spa.nce(r["image"], gt_image, sigma)
        print(f"[{name}] nrmse={r['nrmse']:.4f} nce={r['nce']:.4f}", flush=True)

    metrics = {name: {k: v for k, v in r.items() if k not in ("image", "gt_image")}
              for name, r in results.items()}
    metrics["sigma"] = sigma
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    for name, r in results.items():
        np.savez_compressed(OUTDIR / f"recon_{name}.npz", image=r["image"])
    np.savez_compressed(OUTDIR / "ground_truth.npz", x_true=gt_image)

    # ---------------- visualization: images | linear error | log-scale error ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fs, af2 = results["fullsampled"], results["af2"]
    vmax = np.abs(gt_image).max()

    fig, axes = plt.subplots(3, 3, figsize=(13, 13))
    imgs = [gt_image, fs["image"], af2["image"]]
    titles = ["Ground truth (HCP 105923 anatomy)",
             f"Fully sampled (n_shots={fs['n_shots']})\nNRMSE={fs['nrmse']:.4f}  NCE={fs['nce']:.4f}",
             f"AF=2 (n_shots={af2['n_shots']})\nNRMSE={af2['nrmse']:.4f}  NCE={af2['nce']:.4f}"]
    for ax, img, title in zip(axes[0], imgs, titles):
        ax.imshow(np.abs(img), cmap="gray", vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    diff_fs = np.abs(np.abs(fs["image"]) - np.abs(gt_image))
    diff_af2 = np.abs(np.abs(af2["image"]) - np.abs(gt_image))
    dmax = max(diff_fs.max(), diff_af2.max())
    axes[1, 0].axis("off")
    for ax, diff, title in zip(axes[1, 1:], [diff_fs, diff_af2],
                              ["|fullsampled - GT|", "|AF2 - GT|"]):
        im = ax.imshow(diff, cmap="inferno", vmax=dmax, origin="lower")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.colorbar(im, ax=axes[1, 1:].tolist(), fraction=0.025)

    # log-scale row: skull-boundary error is always the largest in magnitude and swamps the
    # linear-scale colorbar, hiding smaller (often more diagnostically relevant) brain-interior
    # error - a log norm compresses that dynamic range so interior structure becomes visible.
    eps = max(dmax * 1e-4, 1e-6)
    axes[2, 0].axis("off")
    for ax, diff, title in zip(axes[2, 1:], [diff_fs, diff_af2],
                              ["|fullsampled - GT| (log)", "|AF2 - GT| (log)"]):
        im2 = ax.imshow(np.clip(diff, eps, None), cmap="inferno",
                        norm=LogNorm(vmin=eps, vmax=dmax), origin="lower")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.colorbar(im2, ax=axes[2, 1:].tolist(), fraction=0.025)

    plt.suptitle("HCP subject 105923: B1++concomitant+GNL+GIRF in data generation (no B0 "
                "injected),\nB0+B1++concomitant+GNL+GIRF in reconstruction (real per-subject "
                "field map) - fully sampled vs AF=2")
    plt.savefig(OUTDIR / "comparison.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUTDIR / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
