#!/usr/bin/env python3
"""
Run ONCE per subject/field-map/trajectory combination to pick a validated n_segments (see
augmentrum.reconstruction.segmented_phase.find_n_segments's own docstring for why this is not
re-run on every pipeline invocation) - then hardcode the result as PhysicsConfig's default.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/find_n_segments.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import _prepare_context, parse_args  # noqa: E402

from augmentrum.reconstruction.linear_operator import _SumPhaseTerms  # noqa: E402
from augmentrum.reconstruction.segmented_phase import find_n_segments  # noqa: E402


def main():
    sys.argv = [
        "find_n_segments.py",
        "--outdir", "outputs/ismrm_cg_recon_matrix128",
        "--matrix", "128", "--field-strength-t", "3.0", "--slice-offset-mm", "30",
        "--device", "cpu",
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

    positions, t = ctx["positions"], ctx["t_axis"]
    mask = torch.from_numpy(inputs.mask.astype("float32")).reshape(-1)

    full_term = _SumPhaseTerms([ctx["b0_term"], ctx["concomitant_term"], ctx["gnl_term_actual"],
                                ctx["girf_term"]])

    for tol in [0.5, 0.2, 0.1]:
        n, seg, err = find_n_segments(full_term, positions, t, mask=mask, tol=tol,
                                      binning="uniform", n_min=2, n_max=128)
        print(f"tol={tol:.2f} rad -> n_segments={n}, achieved max error (mask-restricted) "
             f"= {err:.4f} rad", flush=True)


if __name__ == "__main__":
    main()
