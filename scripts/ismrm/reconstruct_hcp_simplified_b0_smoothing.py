#!/usr/bin/env python3
"""
Follow-up to reconstruct_hcp_leaveout_b0.py's asymmetric-physics trial, per explicit instruction:
(1) simplify the physics - GNL and concomitant field OFF (in both generation and reconstruction),
keeping the REAL measured GIRF (Bacon) and the REAL measured B0 (105923's own field map) - to
remove possible confounds while investigating the posterior/occipital distortion found last
round; (2) test whether SMOOTHING the B0 map (normalized/masked Gaussian convolution, avoiding
the boundary bias a naive gaussian_filter on a zero-padded masked array would introduce) reduces
that distortion - if it does, that's evidence the distortion is driven by phase-unwrapping/
masking NOISE in the derived field map rather than genuine physics, and smoothing would be worth
adding as a standard reconstruction-side preprocessing step.

Physics (same for BOTH raw_b0 and smoothed_b0 conditions below):
  generation:     B1+ + GIRF only (b0=False, concomitant=False, gnl=False)
  reconstruction: B0 + B1+ + GIRF (b0=True,  concomitant=False, gnl=False)
Still deliberately asymmetric (B0 absent from generation, present in reconstruction) - same
rationale as reconstruct_hcp_leaveout_b0.py: tests the RECONSTRUCTION's own B0-correction
behavior in isolation, not "does real B0 need correcting" (a different, separate question).

AF=2 only (n_shots=200) - the fully-sampled/AF=2 distinction isn't the question this round;
this stays focused on the B0-map-quality question instead.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/reconstruct_hcp_simplified_b0_smoothing.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import (  # noqa: E402
    _prepare_context, _operator_from_context, _dcf_weighted_system, _add_measurement_noise,
    parse_args,
)
from augmentrum.reconstruction.cg import cg_solve  # noqa: E402
from augmentrum.reconstruction.linear_operator import PhysicsConfig  # noqa: E402

OUTDIR = Path("outputs/ismrm_hcp_b0_gnl_concom_off")
N_SHOTS_AF2 = 200
LAMBDA = 0.1
N_SEGMENTS = 32
MAX_ITER = 150
RTOL = 1e-5
SMOOTH_SIGMA_PX = 3.0   # Gaussian sigma in pixels - a starting point, not independently tuned


def masked_smooth(field: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized ("Knutsson") convolution: smooths `field` within `mask` without the boundary
    bias a naive gaussian_filter on a zero-padded masked array would introduce (which would pull
    edge values toward zero simply because the invalid region outside the mask is zero, not
    because the real field is small there)."""
    num = gaussian_filter(field * mask, sigma=sigma)
    den = gaussian_filter(mask.astype(np.float64), sigma=sigma)
    smoothed = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)
    return (smoothed * mask).astype(np.float32)


def run_condition(label, b0_term, ctx, x_true, outdir):
    ctx = dict(ctx)   # shallow copy - swap b0_term without mutating the shared context
    ctx["b0_term"] = b0_term

    gen_config = PhysicsConfig(b0=False, b1plus=True, girf=True, concomitant=False, gnl=False,
                               n_segments=N_SEGMENTS)
    recon_config = PhysicsConfig(b0=True, b1plus=True, girf=True, concomitant=False, gnl=False,
                                 n_segments=N_SEGMENTS)
    op_gen = _operator_from_context(ctx, gen_config)
    op_recon = _operator_from_context(ctx, recon_config)

    t0 = time.time()
    y_ref = op_gen.forward(x_true)
    y_ref = _add_measurement_noise(y_ref)
    print(f"[{label}] y_ref generated (no B0) in {time.time()-t0:.1f}s", flush=True)

    normal_op, rhs = _dcf_weighted_system(op_recon, y_ref, LAMBDA)
    t0 = time.time()
    result = cg_solve(normal_op, rhs, x0=rhs.clone(), max_iter=MAX_ITER, rtol=RTOL)
    elapsed = time.time() - t0
    x_hat = result.image
    image = spa.RepoAdapter._unflatten_to_grid(x_hat.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    print(f"[{label}] iters={result.n_iter} converged={result.converged} ({elapsed:.1f}s)", flush=True)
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
    n_shots, samples_per_shot, dt_s = ctx["n_shots"], ctx["T"] // ctx["n_shots"], ctx["dt_s"]
    device = ctx["device"]

    b0_smoothed = masked_smooth(inputs.b0_hz, mask, SMOOTH_SIGMA_PX)
    np.savez_compressed(OUTDIR / "b0_maps.npz", raw=inputs.b0_hz, smoothed=b0_smoothed, mask=mask)

    raw_b0_flat = adapter._flatten(inputs.b0_hz).astype(np.float64)
    smoothed_b0_flat = adapter._flatten(b0_smoothed).astype(np.float64)
    raw_b0_term = spa._MultiShotStaticOffResonancePhase(
        torch.from_numpy(raw_b0_flat).to(device), n_shots, samples_per_shot, dt_s)
    smoothed_b0_term = spa._MultiShotStaticOffResonancePhase(
        torch.from_numpy(smoothed_b0_flat).to(device), n_shots, samples_per_shot, dt_s)

    results = {}
    for label, b0_term in [("raw_b0", raw_b0_term), ("smoothed_b0", smoothed_b0_term)]:
        results[label] = run_condition(label, b0_term, ctx, x_true, OUTDIR)

    gt_image = spa.RepoAdapter._unflatten_to_grid(x_true.detach().cpu().numpy(), ctx["nx"], ctx["ny"])
    sigma_bg = spa.estimate_background_sigma(results["raw_b0"]["image"], mask)
    for label, r in results.items():
        r["nrmse"] = spa.nrmse(gt_image, r["image"])
        r["nce"] = spa.nce(r["image"], gt_image, sigma_bg)
        print(f"[{label}] nrmse={r['nrmse']:.4f} nce={r['nce']:.4f}", flush=True)

    metrics = {label: {k: v for k, v in r.items() if k != "image"} for label, r in results.items()}
    with open(OUTDIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    for label, r in results.items():
        np.savez_compressed(OUTDIR / f"recon_{label}.npz", image=r["image"])
    np.savez_compressed(OUTDIR / "ground_truth.npz", x_true=gt_image)

    # ---------------- visualization ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    raw, sm = results["raw_b0"], results["smoothed_b0"]
    vmax = np.abs(gt_image).max()

    fig, axes = plt.subplots(3, 4, figsize=(17, 13))
    axes[0, 0].imshow(np.abs(gt_image), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 0].set_title("Ground truth")
    axes[0, 1].imshow(inputs.b0_hz, cmap="RdBu_r", vmin=-150, vmax=150, origin="lower")
    axes[0, 1].set_title(f"Raw B0 map (sigma=0)")
    axes[0, 2].imshow(np.abs(raw["image"]), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 2].set_title(f"Recon, raw B0\nNRMSE={raw['nrmse']:.4f}  NCE={raw['nce']:.4f}")
    axes[0, 3].imshow(np.abs(sm["image"]), cmap="gray", vmax=vmax, origin="lower")
    axes[0, 3].set_title(f"Recon, smoothed B0 (sigma={SMOOTH_SIGMA_PX}px)\n"
                        f"NRMSE={sm['nrmse']:.4f}  NCE={sm['nce']:.4f}")
    axes[1, 0].axis("off")
    im_b0 = axes[1, 1].imshow(b0_smoothed, cmap="RdBu_r", vmin=-150, vmax=150, origin="lower")
    axes[1, 1].set_title("Smoothed B0 map")
    plt.colorbar(im_b0, ax=axes[1, 1], fraction=0.046)

    diff_raw = np.abs(np.abs(raw["image"]) - np.abs(gt_image))
    diff_sm = np.abs(np.abs(sm["image"]) - np.abs(gt_image))
    dmax = max(diff_raw.max(), diff_sm.max())
    im_d = axes[1, 2].imshow(diff_raw, cmap="inferno", vmax=dmax, origin="lower")
    axes[1, 2].set_title("|raw B0 recon - GT|")
    axes[1, 3].imshow(diff_sm, cmap="inferno", vmax=dmax, origin="lower")
    axes[1, 3].set_title("|smoothed B0 recon - GT|")
    plt.colorbar(im_d, ax=axes[1, 2:].tolist(), fraction=0.025)

    eps = max(dmax * 1e-4, 1e-6)
    axes[2, 0].axis("off")
    axes[2, 1].axis("off")
    im_l = axes[2, 2].imshow(np.clip(diff_raw, eps, None), cmap="inferno",
                            norm=LogNorm(vmin=eps, vmax=dmax), origin="lower")
    axes[2, 2].set_title("|raw B0 recon - GT| (log)")
    axes[2, 3].imshow(np.clip(diff_sm, eps, None), cmap="inferno",
                      norm=LogNorm(vmin=eps, vmax=dmax), origin="lower")
    axes[2, 3].set_title("|smoothed B0 recon - GT| (log)")
    plt.colorbar(im_l, ax=axes[2, 2:].tolist(), fraction=0.025)

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("HCP 105923, AF=2, GNL+concomitant OFF, measured GIRF+B0: raw vs smoothed B0 map\n"
                "(generation: B1++GIRF only; reconstruction: B0+B1++GIRF)")
    plt.savefig(OUTDIR / "comparison.png", dpi=120, bbox_inches="tight")
    print(f"saved {OUTDIR / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
