#!/usr/bin/env python3
"""
Isolates whether the horizontal banding/striping artifact found in
reconstruct_hcp_simplified_b0_smoothing.py's comparison is a pure k-space sampling/undersampling
artifact, independent of ANY physics modeling (B0, B1+, concomitant, GNL, GIRF) or the asymmetric
B0-in-recon-only setup used in every HCP trial so far this session.

BOTH generation and reconstruction use PhysicsConfig with every flag False (b0=b1plus=concomitant
=gnl=girf=False) - the "R0_nominal" config, literally nothing beyond the real spiral trajectory
itself, GriddingNUFFT, DCF, and CG. If the banding still appears here, it conclusively confirms a
pure k-space/undersampling origin, not anything related to B0 or the generation/reconstruction
model asymmetry tested in every prior HCP trial.

AF=2 (n_shots=200), matching the condition where the banding was first observed.

The comparison PNG displays the actual k-space trajectory (the real spiral sample locations used)
directly below the ground truth image, per explicit instruction.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/reconstruct_hcp_kspace_only.py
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

OUTDIR = Path("outputs/ismrm_hcp_kspace_only")
N_SHOTS_AF2 = 200
LAMBDA = 0.1
MAX_ITER = 150
RTOL = 1e-5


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

    # Nothing on, either side - literally the real spiral trajectory + NUFFT + DCF + CG only.
    config = PhysicsConfig(b0=False, b1plus=False, girf=False, concomitant=False, gnl=False)
    op = _operator_from_context(ctx, config)

    t0 = time.time()
    y_ref = op.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)
    print(f"y_ref generated (k-space sampling only) in {time.time()-t0:.1f}s", flush=True)

    normal_op, rhs = _dcf_weighted_system(op, y_ref, LAMBDA)
    t0 = time.time()
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=MAX_ITER, rtol=RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    gt_image = spa.RepoAdapter._unflatten_to_grid(x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    print(f"iters={result.n_iter} converged={result.converged} ({elapsed:.1f}s)", flush=True)

    nrmse = spa.nrmse(gt_image, image)
    sigma_bg = spa.estimate_background_sigma(image, mask)
    nce = spa.nce(image, gt_image, sigma_bg)
    print(f"nrmse={nrmse:.4f} nce={nce:.4f}", flush=True)

    np.savez_compressed(OUTDIR / "recon_kspace_only.npz", image=image)
    np.savez_compressed(OUTDIR / "ground_truth.npz", x_true=gt_image)
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(dict(nrmse=nrmse, nce=nce, iterations=result.n_iter,
                      converged=result.converged, runtime_s=elapsed), f, indent=2)

    # ---------------- visualization ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    coords = ctx["coords_nominal"]   # (T, 2) normalized [-0.5, 0.5) k-space sample locations
    vmax = np.abs(gt_image).max()
    diff = np.abs(np.abs(image) - np.abs(gt_image))
    dmax = diff.max()
    eps = max(dmax * 1e-4, 1e-6)

    fig, axes = plt.subplots(3, 2, figsize=(9, 13))
    axes[0, 0].imshow(np.abs(gt_image), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 0].set_title("Ground truth")
    axes[0, 1].imshow(np.abs(image), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 1].set_title(f"Recon, k-space sampling only (AF=2)\nNRMSE={nrmse:.4f}  NCE={nce:.4f}")

    axes[1, 0].plot(coords[:, 0], coords[:, 1], ",", color="black", markersize=0.5, alpha=0.5)
    axes[1, 0].set_xlim(-0.5, 0.5)
    axes[1, 0].set_ylim(-0.5, 0.5)
    axes[1, 0].set_aspect("equal")
    axes[1, 0].set_title(f"k-space trajectory (n_shots={N_SHOTS_AF2}, {coords.shape[0]} samples)")

    im_d = axes[1, 1].imshow(diff, cmap="inferno", vmax=dmax, origin="lower")
    axes[1, 1].set_title("|recon - GT|")
    plt.colorbar(im_d, ax=axes[1, 1], fraction=0.046)

    axes[2, 0].axis("off")
    im_l = axes[2, 1].imshow(np.clip(diff, eps, None), cmap="inferno",
                            norm=LogNorm(vmin=eps, vmax=dmax), origin="lower")
    axes[2, 1].set_title("|recon - GT| (log)")
    plt.colorbar(im_l, ax=axes[2, 1], fraction=0.046)

    for ax in [axes[0, 0], axes[0, 1], axes[1, 1], axes[2, 1]]:
        ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("HCP 105923, AF=2: k-space sampling only (NO B0/B1+/concomitant/GNL/GIRF,\n"
                "either side) - isolates whether the banding is a pure undersampling artifact")
    plt.tight_layout()
    plt.savefig(OUTDIR / "comparison.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUTDIR / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
