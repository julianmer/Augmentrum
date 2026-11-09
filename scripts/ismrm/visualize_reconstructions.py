#!/usr/bin/env python3
"""
Visual comparison panels for a figure_physics_informed_cg.py output directory: for each
reconstruction, ground truth | B0 map | reconstructed image | |difference|, with NRMSE labeled -
so reconstruction quality can be judged by eye, not just by a single NRMSE number in metrics.json.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/visualize_reconstructions.py \
      --outdir outputs/ismrm_cg_recon_matrix128
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def mag(x):
    return np.abs(x)


def _imshow_clean(ax, img, cmap="gray", vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()
    outdir = Path(args.outdir)

    prep = np.load(outdir / "prepared_inputs.npz")
    anatomy, b0_hz, mask = prep["anatomy"], prep["b0_hz"], prep["mask"]
    b0_v = np.percentile(np.abs(b0_hz[mask > 0]), 95) if np.any(mask > 0) else np.max(np.abs(b0_hz))

    gt = mag(np.load(outdir / "ground_truth.npz")["x_true"])
    gt_lo, gt_hi = np.percentile(gt, [1, 99])

    with open(outdir / "metrics.json") as f:
        rows = json.load(f)

    vis_dir = outdir / "visualizations"
    vis_dir.mkdir(exist_ok=True, parents=True)

    fig_all, axes_all = plt.subplots(len(rows), 4, figsize=(12, 3 * len(rows)), facecolor="white")
    if len(rows) == 1:
        axes_all = axes_all[None, :]

    for i, row in enumerate(rows):
        name = row["reconstruction"]
        recon_path = outdir / f"recon_{name}.npz"
        if not recon_path.exists():
            continue
        recon = mag(np.load(recon_path)["image"])
        diff = np.abs(recon - gt)

        # Individual per-config panel
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), facecolor="white")
        for ax_row in (axes, axes_all[i]):
            _imshow_clean(ax_row[0], gt, "gray", gt_lo, gt_hi)
            ax_row[0].set_title("Ground truth" if ax_row is axes else "", fontsize=9)
            _imshow_clean(ax_row[1], b0_hz, "coolwarm", -b0_v, b0_v)
            ax_row[1].set_title(r"$\Delta B_0$ [Hz]" if ax_row is axes else "", fontsize=9)
            _imshow_clean(ax_row[2], recon, "gray", gt_lo, gt_hi)
            ax_row[2].set_title(f"Reconstruction\nNRMSE={row['nrmse']:.3f}" if ax_row is axes
                                else f"{name}\nNRMSE={row['nrmse']:.3f}", fontsize=9)
            _imshow_clean(ax_row[3], diff, "gray", 0, gt_hi * 0.5)
            ax_row[3].set_title("|difference|" if ax_row is axes else "", fontsize=9)
        fig.suptitle(f"{name}  (converged={row['converged']}, iters={row['iterations']})",
                    fontsize=10)
        fig.tight_layout()
        fig.savefig(vis_dir / f"{name}.png", dpi=args.dpi, facecolor="white")
        plt.close(fig)
        print(f"wrote {vis_dir / f'{name}.png'}")

    fig_all.tight_layout()
    fig_all.savefig(vis_dir / "_all_reconstructions.png", dpi=args.dpi, facecolor="white")
    plt.close(fig_all)
    print(f"wrote {vis_dir / '_all_reconstructions.png'}")


if __name__ == "__main__":
    main()
