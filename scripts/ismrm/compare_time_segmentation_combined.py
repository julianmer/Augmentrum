#!/usr/bin/env python3
"""
Extends compare_time_segmentation.py (B0-only) to the COMBINED phase (B0 + concomitant + GNL +
GIRF-as-phase-term) - the case frequency-segmentation's own PhysicsConfig docstring documents as
plateauing at ~pi regardless of segment count, because binning by one scalar severity can't
jointly resolve several independently-varying superposed sources. Time-segmentation doesn't bin
by severity at all - it evaluates the TRUE combined phase exactly at each segment's representative
time, for every voxel simultaneously - so that specific failure mode should not apply here. This
checks whether it actually doesn't, on the real trajectory/field maps.

Uses the exact same _SumPhaseTerms combiner LinearMRIOperator itself uses (see
linear_operator.py's own ".prepare()") - no new phase-term code, per the "reuse, don't reinvent"
discussion.

NOTE: this script measures APPROXIMATION ERROR ONLY (pure CPU arithmetic over already-computed
phase tensors) - it says nothing about whether a reconstruction using this would be fast enough to
run; see CG_FITTING_STATUS.md's 2026-11-08 entry on the measured per-NUFFT-call cost floor that
makes the segment counts found here impractical to actually wire into LinearMRIOperator without
further NUFFT-level engineering.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/compare_time_segmentation_combined.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import _prepare_context, parse_args  # noqa: E402

from augmentrum.reconstruction.linear_operator import _SumPhaseTerms  # noqa: E402
from augmentrum.reconstruction.time_segmented_phase import (  # noqa: E402
    TimeSegmentedPhaseTerm, divisors,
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
    n_shots = ctx["n_shots"]
    T = ctx["T"]
    samples_per_shot = T // n_shots
    dt_s = ctx["dt_s"]

    # The SAME 4 terms R5_full/full_config activates - girf modeled as the phase term (not a
    # trajectory swap), gnl_term_actual (matches girf=True's convention in _operator_from_context)
    combined_term = _SumPhaseTerms([
        ctx["b0_term"], ctx["concomitant_term"], ctx["gnl_term_actual"], ctx["girf_term"],
    ])

    print(f"n_shots={n_shots}, samples_per_shot={samples_per_shot}, T={T}", flush=True)
    divs = divisors(samples_per_shot)
    print(f"divisors of samples_per_shot: {divs}", flush=True)

    phi_full_cpu = combined_term.phase(positions.cpu(), t.cpu())
    print(f"max |phi_full| (combined, rad): {phi_full_cpu.abs().max().item():.3f}", flush=True)

    print(f"\n{'segments_per_shot':>18} | {'total realized segs':>20} | "
         f"{'max err, combined (rad)':>24}", flush=True)
    print("-" * 68)
    for sps in divs:
        seg = TimeSegmentedPhaseTerm(segments_per_shot=sps).prepare(
            combined_term, positions, t, n_shots, samples_per_shot, dt_s, phi_full_cpu=phi_full_cpu)
        err = seg.max_abs_representation_error(combined_term, positions, t, phi_exact=phi_full_cpu)
        print(f"{sps:>18} | {n_shots * sps:>20} | {err:>24.4f}", flush=True)


if __name__ == "__main__":
    main()
