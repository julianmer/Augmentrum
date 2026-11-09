#!/usr/bin/env python3
"""
Validates augmentrum.reconstruction.time_segmented_phase.TimeSegmentedPhaseTerm (B0-only) against
the real B0 map/trajectory, mirroring find_n_segments.py's/compare_binning_schemes.py's own
methodology so the error numbers are directly comparable to the already-validated
frequency/severity-segmented curve (pi -> 1.48 -> 0.82 -> 0.41 -> 0.27 rad at n_segments =
8/16/32/64/128, uniform binning).

Two things are checked:
  1. Does per-shot-ALIGNED time segmentation actually reduce worst-case phase error as
     segments_per_shot grows, the way frequency segmentation does with n_segments?
  2. Does naively chunking the GLOBAL (shot-unaware) time axis really perform much worse, as
     argued in time_segmented_phase.py's own docstring - rather than just asserting this, confirm
     it numerically at a couple of segment counts.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/compare_time_segmentation.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import _prepare_context, parse_args  # noqa: E402

from augmentrum.reconstruction.time_segmented_phase import (  # noqa: E402
    TimeSegmentedPhaseTerm, _naive_global_segment_bounds, divisors,
)


def main():
    sys.argv = ["x", "--outdir", "outputs/ismrm_cg_recon_matrix128", "--matrix", "128",
               "--field-strength-t", "3.0", "--slice-offset-mm", "30", "--device", "cpu"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    adapter = spa.RepoAdapter(None, None, outdir=Path(args.outdir), field_strength_t=3.0,
                              device="cpu", slice_offset_m=0.03)
    ctx = _prepare_context(adapter, inputs)

    positions, t = ctx["positions"], ctx["t_axis"]
    b0_only = ctx["b0_term"]
    n_shots = ctx["n_shots"]
    T = ctx["T"]
    samples_per_shot = T // n_shots
    dt_s = ctx["dt_s"]
    print(f"n_shots={n_shots}, samples_per_shot={samples_per_shot}, T={T}, dt_s={dt_s:.3g}",
         flush=True)

    divs = divisors(samples_per_shot)
    print(f"divisors of samples_per_shot ({samples_per_shot}): {divs}", flush=True)

    phi_full_cpu = b0_only.phase(positions.cpu(), t.cpu())   # (N, T) - computed ONCE, reused for
                                                             # every candidate below (same
                                                             # cost-avoidance as the frequency-
                                                             # segmented comparison scripts)

    # Pick a representative spread of segments_per_shot values from the real divisor list -
    # smallest, a few log-spaced midpoints, and the largest - rather than an arbitrary hardcoded
    # list that might not even divide evenly.
    if len(divs) <= 6:
        candidates = divs
    else:
        idxs = sorted(set(int(round(x)) for x in
                          np.geomspace(0, len(divs) - 1, 6).round().astype(int)))
        candidates = [divs[i] for i in idxs]

    print(f"\n{'segments_per_shot':>18} | {'total realized segs':>20} | "
         f"{'max err, per-shot aligned (rad)':>32}", flush=True)
    print("-" * 78)
    for sps in candidates:
        seg = TimeSegmentedPhaseTerm(segments_per_shot=sps).prepare(
            b0_only, positions, t, n_shots, samples_per_shot, dt_s, phi_full_cpu=phi_full_cpu)
        err = seg.max_abs_representation_error(b0_only, positions, t, phi_exact=phi_full_cpu)
        print(f"{sps:>18} | {n_shots * sps:>20} | {err:>32.4f}", flush=True)

    # --- naive (shot-unaware) global chunking, for direct comparison at matching TOTAL segment
    # counts - confirms numerically that alignment matters, rather than asserting it ---
    print(f"\n{'total segments':>15} | {'max err, naive global chunking (rad)':>38}", flush=True)
    print("-" * 56)
    for sps in candidates[:4]:   # a few small cases - naive chunking at the LARGEST candidate
                                # would need total_segments = n_shots*sps, i.e. tens of thousands
                                # of python-level loop iterations in _naive_global_segment_bounds;
                                # the point (does alignment matter) is already established by the
                                # smaller cases, so the largest ones aren't worth the time here.
        total_segments = n_shots * sps
        seg_of_sample = _naive_global_segment_bounds(T, total_segments).to(positions.device)
        # representative time per naive segment = GLOBAL sample index at its center, evaluated
        # via the SAME phi_full_cpu (no re-evaluation of the phase term needed)
        edges = torch.linspace(0, T, total_segments + 1).round().long()
        centers = ((edges[:-1] + edges[1:]) // 2).clamp(max=T - 1)
        phi_rep = phi_full_cpu[:, centers]                      # (N, total_segments)
        phi_approx = phi_rep[:, seg_of_sample.cpu()]             # (N, T)
        diff = torch.remainder(phi_full_cpu - phi_approx + torch.pi, 2 * torch.pi) - torch.pi
        err_naive = float(torch.max(torch.abs(diff)))
        print(f"{total_segments:>15} | {err_naive:>38.4f}", flush=True)


if __name__ == "__main__":
    main()
