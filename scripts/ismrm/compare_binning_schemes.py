#!/usr/bin/env python3
"""
Compares binning scheme x representative-curve combinations against the REAL B0 map/trajectory
(matrix=128), at matching segment counts - the real test, after the synthetic sanity checks found
mixed/inconclusive results that may just reflect the specific synthetic distributions tried, not
anything about the real field map.

Run with the python3.13 conda env:
  /home/johnlamaster/miniconda3/envs/python3.13/bin/python scripts/ismrm/compare_binning_schemes.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spatial_physics_ablation as spa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_physics_informed_cg import _prepare_context, parse_args  # noqa: E402

from augmentrum.reconstruction.segmented_phase import SegmentedPhaseTerm  # noqa: E402


def main():
    sys.argv = ["x", "--outdir", "outputs/ismrm_cg_recon_matrix128", "--matrix", "128",
               "--field-strength-t", "3.0", "--slice-offset-mm", "30", "--device", "cpu"]
    args = parse_args()
    inputs = spa.load_or_prepare_inputs(args)
    adapter = spa.RepoAdapter(None, None, outdir=Path(args.outdir), field_strength_t=3.0,
                              device="cpu", slice_offset_m=0.03)
    ctx = _prepare_context(adapter, inputs)

    positions, t = ctx["positions"], ctx["t_axis"]
    mask = torch.from_numpy(inputs.mask.astype("float32")).reshape(-1)
    b0_only = ctx["b0_term"]

    phi_full_cpu = b0_only.phase(positions.cpu(), t.cpu())

    print(f"{'n_segments':>10} | {'binning':>10} | {'representative':>14} | {'max err (rad)':>13}")
    print("-" * 60)
    for n_segments in [8, 16, 32, 64]:
        for binning in ["quantile", "uniform", "adaptive"]:
            for representative in ["exact", "lsq"]:
                seg = SegmentedPhaseTerm(n_segments=n_segments, binning=binning,
                                        representative=representative, adaptive_tol=0.1).prepare(
                    b0_only, positions, t, mask=mask, phi_full_cpu=phi_full_cpu)
                err = seg.max_abs_representation_error(b0_only, positions, t, mask=mask,
                                                       phi_exact=phi_full_cpu)
                n_bins_used = seg.bin_masks.shape[0]
                print(f"{n_segments:>10} | {binning:>10} | {representative:>14} | {err:>13.4f} "
                     f"(bins={n_bins_used})", flush=True)


if __name__ == "__main__":
    main()
