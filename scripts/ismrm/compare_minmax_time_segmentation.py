#!/usr/bin/env python3
"""
Validates MinMaxTimeSegmentedPhaseTerm (the standard Noll/Man-Pauly-Macovski/Sutton-Fessler
"min-max" time-segmented method - see its own docstring) against the real B0 map AND the combined
(B0+concomitant+GNL+GIRF) phase, at small L (segments per shot) - the whole point being that this
should need far fewer segments than TimeSegmentedPhaseTerm's nearest-neighbor approach (which
needed 45,400 total segments for comparable accuracy, impractically expensive per
CG_FITTING_STATUS.md's 2026-11-08 cost measurement).

Error is reported as max COMPLEX exponential error (|exp(i*phi_true) - y_approx|), not a phase-
only metric, since the fitted coefficients are a general linear combination, not necessarily
unit-modulus - see MinMaxTimeSegmentedPhaseTerm.max_abs_complex_error's own docstring.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/compare_minmax_time_segmentation.py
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
from augmentrum.reconstruction.time_segmented_phase import MinMaxTimeSegmentedPhaseTerm  # noqa: E402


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
    mask = torch.from_numpy(inputs.mask.astype("float32")).reshape(-1)

    b0_only = ctx["b0_term"]
    combined_term = _SumPhaseTerms([
        ctx["b0_term"], ctx["concomitant_term"], ctx["gnl_term_actual"], ctx["girf_term"],
    ])

    print(f"n_shots={n_shots}, samples_per_shot={samples_per_shot}, T={T}", flush=True)

    for name, term in [("B0-only", b0_only), ("combined (B0+concom+GNL+GIRF)", combined_term)]:
        print(f"\n=== {name} ===", flush=True)
        phi_full_cpu = term.phase(positions.cpu(), t.cpu())
        print(f"max |phi_full| (rad): {phi_full_cpu.abs().max().item():.3f}", flush=True)
        print(f"{'L (segs/shot)':>14} | {'max complex err':>16}", flush=True)
        print("-" * 34)
        for L in [2, 4, 8, 12, 16, 24, 32]:
            mm = MinMaxTimeSegmentedPhaseTerm(n_segments_per_shot=L, n_training_voxels=300).prepare(
                term, positions, t, n_shots, samples_per_shot, dt_s, mask=mask, phi_full_cpu=phi_full_cpu)
            err = mm.max_abs_complex_error(term, positions, t, n_shots, samples_per_shot,
                                           phi_exact=phi_full_cpu, mask=mask)
            print(f"{L:>14} | {err:>16.6f}", flush=True)


if __name__ == "__main__":
    main()
