#!/usr/bin/env python3
"""
Overnight ablation isolating the source of the horizontal banding artifact found in
reconstruct_hcp_simplified_b0_smoothing.py. Continues with subject 105923 (not switching to a
confirmed-raw T1w - per explicit instruction, since even if 105923 turns out to already be
corrected, applying our own synthetic/real physics on top is then safe, not "doubling" anything).

Scope, per explicit instruction:
  - B1+:         ON throughout (not implicated)
  - GNL:         ON throughout (dummy-fixture displacement measured directly: mean 0.34mm, max
                 0.83mm at FOV corners, sub-pixel at this matrix's ~1.72mm pixel size - confirmed
                 empirically, not assumed, so not a plausible source of macroscopic banding)
  - Concomitant: OFF throughout (not applicable at 3T)
  - B0 config (3 levels): matched-off (both sides off), matched-on (both sides on, real
                105923 field map), mismatched (generation off, reconstruction on - the asymmetric
                setup that originally showed the banding)
  - GIRF (2 levels): on (measured Bacon GIRF) / off

6 conditions total (3 x 2), AF=2 only (n_shots=200) - the sampling level where banding was
observed; fully-sampled is out of scope for this round.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/ablation_banding_source.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import (  # noqa: E402
    _prepare_context, _operator_from_context, _dcf_weighted_system, _add_measurement_noise,
    parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_ablation_banding_source")
N_SHOTS_AF2 = 200
LAMBDA = 0.1
N_SEGMENTS = 32
MAX_ITER = 150
RTOL = 1e-5

B0_CONDITIONS = {
    "b0_matched_off": dict(gen_b0=False, recon_b0=False),
    "b0_matched_on": dict(gen_b0=True, recon_b0=True),
    "b0_mismatched": dict(gen_b0=False, recon_b0=True),
}
GIRF_CONDITIONS = {"girf_on": True, "girf_off": False}


def run_condition(label, gen_b0, recon_b0, girf, ctx, x_true):
    gen_config = PhysicsConfig(b0=gen_b0, b1plus=True, girf=girf, concomitant=False, gnl=True,
                               n_segments=N_SEGMENTS)
    recon_config = PhysicsConfig(b0=recon_b0, b1plus=True, girf=girf, concomitant=False, gnl=True,
                                 n_segments=N_SEGMENTS)
    op_gen = _operator_from_context(ctx, gen_config)
    op_recon = _operator_from_context(ctx, recon_config)

    t0 = time.time()
    y_ref = op_gen.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)
    gen_time = time.time() - t0

    normal_op, rhs = _dcf_weighted_system(op_recon, y_ref, LAMBDA)
    t0 = time.time()
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=MAX_ITER, rtol=RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    print(f"[{label}] y_ref={gen_time:.1f}s iters={result.n_iter} converged={result.converged} "
         f"({elapsed:.1f}s)", flush=True)
    return dict(image=image, iterations=result.n_iter, converged=result.converged,
               runtime_s=elapsed)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["x", "--outdir", str(OUTDIR), "--matrix", "128", "--field-strength-t", "3.0",
               "--anatomy-source", "hcp", "--slice-offset-mm", "30", "--device", "cuda"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    mask = inputs.mask

    adapter = spa.RepoAdapter(None, None, outdir=OUTDIR, field_strength_t=args.field_strength_t,
                              device="cuda", slice_offset_m=args.slice_offset_mm / 1000.0,
                              n_shots=N_SHOTS_AF2)
    ctx = _prepare_context(adapter, inputs)
    x_true = ctx["x_true"]
    gt_image = spa.RepoAdapter._unflatten_to_grid(x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"])

    results = {}
    for b0_label, b0_cfg in B0_CONDITIONS.items():
        for girf_label, girf in GIRF_CONDITIONS.items():
            label = f"{b0_label}__{girf_label}"
            results[label] = run_condition(label, b0_cfg["gen_b0"], b0_cfg["recon_b0"], girf,
                                           ctx, x_true)

    sigma_bg = spa.estimate_background_sigma(results["b0_matched_off__girf_on"]["image"], mask)
    for label, r in results.items():
        r["nrmse"] = spa.nrmse(gt_image, r["image"])
        r["nce"] = spa.nce(r["image"], gt_image, sigma_bg)
        print(f"[{label}] nrmse={r['nrmse']:.4f} nce={r['nce']:.4f}", flush=True)
        np.savez_compressed(OUTDIR / f"recon_{label}.npz", image=r["image"])

    np.savez_compressed(OUTDIR / "ground_truth.npz", x_true=gt_image)
    metrics = {label: {k: v for k, v in r.items() if k != "image"} for label, r in results.items()}
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---------------- visualization: 3 (B0) x 2 (GIRF) grid, images + log-error ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    vmax = np.abs(gt_image).max()
    b0_labels = list(B0_CONDITIONS.keys())
    girf_labels = list(GIRF_CONDITIONS.keys())

    fig, axes = plt.subplots(len(b0_labels) + 1, len(girf_labels) + 1, figsize=(10, 16))
    axes[0, 0].imshow(np.abs(gt_image), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 0].set_title("Ground truth", fontsize=9)
    axes[0, 1].axis("off")
    axes[0, 2].axis("off")

    for i, b0_label in enumerate(b0_labels):
        for j, girf_label in enumerate(girf_labels):
            label = f"{b0_label}__{girf_label}"
            r = results[label]
            ax = axes[i + 1, j + 1]
            ax.imshow(np.abs(r["image"]), cmap="gray", vmax=vmax, origin="lower")
            ax.set_title(f"{b0_label}\n{girf_label}\nNRMSE={r['nrmse']:.3f} NCE={r['nce']:.2f}",
                        fontsize=8)
        axes[i + 1, 0].axis("off")
        axes[i + 1, 0].text(0.5, 0.5, b0_label, ha="center", va="center", fontsize=10,
                            transform=axes[i + 1, 0].transAxes, rotation=90)

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("Banding-source ablation: B0 config x GIRF\n"
                "(B1++GNL on throughout - GNL confirmed sub-pixel; concomitant off - not "
                "applicable at 3T)", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTDIR / "comparison.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUTDIR / 'comparison.png'}", flush=True)

    # log-scale error grid, same layout
    fig2, axes2 = plt.subplots(len(b0_labels), len(girf_labels), figsize=(8, 12))
    diffs = {label: np.abs(np.abs(r["image"]) - np.abs(gt_image)) for label, r in results.items()}
    dmax = max(d.max() for d in diffs.values())
    eps = max(dmax * 1e-4, 1e-6)
    for i, b0_label in enumerate(b0_labels):
        for j, girf_label in enumerate(girf_labels):
            label = f"{b0_label}__{girf_label}"
            ax = axes2[i, j]
            im = ax.imshow(np.clip(diffs[label], eps, None), cmap="inferno",
                           norm=LogNorm(vmin=eps, vmax=dmax), origin="lower")
            ax.set_title(label, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=axes2.tolist(), fraction=0.025)
    plt.suptitle("Log-scale |recon - GT| for every condition")
    plt.savefig(OUTDIR / "comparison_log_error.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUTDIR / 'comparison_log_error.png'}", flush=True)


if __name__ == "__main__":
    main()
