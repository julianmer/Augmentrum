#!/usr/bin/env python3
"""
Diagnostic (not part of the figure pipeline): quantifies how much representation error the
piecewise-constant phase segmentation (SegmentedPhaseTerm, n_segments=8 by default everywhere in
figure_physics_informed_cg.py) actually introduces at the REAL trajectory/resolution used for the
ISMRM CG reconstruction experiment - this has never been checked before (max_abs_representation_error
exists but was previously only ever exercised in a synthetic unit test, never against real data).

Answers: is n_segments=8 a reasonable approximation, or is a nontrivial fraction of the "why isn't
this model working" story just segmentation error that is CONFOUNDED with the ablation's own
intentionally-missing-physics error (each PhysicsConfig builds its own independent
SegmentedPhaseTerm from only its own active terms)?

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/check_segmentation_error.py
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
from augmentrum.reconstruction.segmented_phase import SegmentedPhaseTerm  # noqa: E402


def main():
    # Same setup as the real ismrm_cg_recon_matrix128 experiment: Shepp-Logan anatomy (default),
    # matrix=128, 3T, 30mm slice offset.
    sys.argv = [
        "check_segmentation_error.py",
        "--outdir", "outputs/ismrm_cg_recon_matrix128",
        "--matrix", "128", "--field-strength-t", "3.0", "--slice-offset-mm", "30",
        "--device", "cpu",   # max_abs_representation_error needs one (N,T) float64 tensor per
                             # phase term (~11.9GB at matrix=128) - SegmentedPhaseTerm.prepare()
                             # itself always does this exact computation on CPU for the same
                             # reason (see its own docstring); this diagnostic never calls
                             # op.forward/adjoint, so there is no actual need for the GPU here.
    ]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    adapter = spa.RepoAdapter(
        Path(args.augmentrum_root).resolve() if args.augmentrum_root else None,
        Path(args.girfsim_root).resolve() if args.girfsim_root else None,
        outdir=Path(args.outdir), field_strength_t=args.field_strength_t, device=args.device,
        slice_offset_m=args.slice_offset_mm / 1000.0,
    )
    ctx = _prepare_context(adapter, inputs)

    positions = ctx["positions"]
    t = ctx["t_axis"]

    full_term = _SumPhaseTerms([ctx["b0_term"], ctx["concomitant_term"], ctx["gnl_term_actual"],
                                ctx["girf_term"]])
    b0_only = ctx["b0_term"]

    print(f"{'n_segments':>10} | {'max err, FULL (rad)':>20} | {'max err, B0-only (rad)':>22}")
    print("-" * 58)
    for n_segments in [4, 8, 16, 32, 64, 128]:
        seg_full = SegmentedPhaseTerm(n_segments=n_segments).prepare(full_term, positions, t)
        err_full = seg_full.max_abs_representation_error(full_term, positions, t)

        seg_b0 = SegmentedPhaseTerm(n_segments=n_segments).prepare(b0_only, positions, t)
        err_b0 = seg_b0.max_abs_representation_error(b0_only, positions, t)

        print(f"{n_segments:>10} | {err_full:>20.4f} | {err_b0:>22.4f}", flush=True)

    print("\nFor reference: a max error approaching or exceeding pi radians means the piecewise-"
          "constant approximation can flip the sign of exp(i*phi) entirely for at least one "
          "(voxel, time) pair - a qualitative, not just quantitative, model-mismatch source "
          "distinct from the ablation's own intentionally-missing physics terms.")


if __name__ == "__main__":
    main()
