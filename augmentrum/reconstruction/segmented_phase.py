"""
Generic severity/frequency-segmented approximation of a spatially- AND temporally-varying phase
term exp(i*phi(r,t)), for use inside a fast (gridding-NUFFT-based) forward/adjoint operator pair.

Why this exists: B0, concomitant-field, and gradient-nonlinearity (GNL) phase terms in this repo
(StaticOffResonancePhase, _MultiShotConcomitantPhase, GradientNonlinearityPhase - see
scripts/spatial_physics_ablation.py and girf_mrsi_extensions.py) are all evaluated EXACTLY, per
voxel per time sample - correct for one-shot forward simulation, but each one individually costs
O(N*T) and a CG solve needs dozens of forward+adjoint calls, making that cost prohibitive.
A real frequency-segmented B0 implementation already exists (augmentrum/augmentation/
field_inhomogeneity.py's FieldInhomogeneity) but is fused into that module's own augmentation
pipeline, not available as a reusable forward/adjoint pair, and nothing equivalent exists at all
for concomitant/GNL (confirmed by direct code inspection, not assumed).

This module generalizes the classical frequency-segmented off-resonance correction (Noll et al.)
to an ARBITRARY phase term, by exploiting the fact that every PhaseTerm-like object here already
implements ".phase(positions, t) -> (N, T) real tensor": voxels are binned by a scalar "severity"
(by default, RMS-over-t of that same term's own phase - already exactly what this repo's own
RMS-over-readout phase maps use for the ablation figure), and each bin is represented not by a
fitted/parametric curve but by the EXACT phase-vs-time curve at one representative voxel drawn
from that bin. Full phi(r, t) is then approximated as piecewise-constant over bins in r. More
segments -> closer to the exact per-voxel phase; the number of segments is this scheme's only
free accuracy/cost knob (consistent with the handover's own "frequency-segments"/"severity-bins"
language), and the SAME representative-voxel-curve machinery applies unchanged to B0, concomitant,
or GNL, so there is no per-physics-term special-casing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SegmentedPhaseTerm:
    """
    A piecewise-constant-in-r approximation of a PhaseTerm's exp(i*phi(r,t)), ready to be used
    as "per-bin spatial mask" x "per-bin temporal exp(i*phi) curve" inside a fast NUFFT-based
    forward/adjoint pair (see LinearMRIOperator).

    Call ".prepare(phase_term, positions, t)" once (an expensive, exact evaluation - reuse the
    result across every CG iteration/every forward-adjoint call, per the handover's own "cache
    every static quantity possible").
    """
    n_segments: int
    # "quantile" (equal-population bins), "uniform" (equal-width bins), or "adaptive" (recursive
    # bisection: repeatedly split whichever bin has the largest internal representation error,
    # up to n_segments bins or until "adaptive_tol" is met - concentrates resolution where the
    # field actually varies fastest, rather than spreading it uniformly across the whole range).
    binning: str = "quantile"
    adaptive_tol: float = 0.3    # radians; only used when binning == "adaptive"
    # "exact" (original): each bin's curve is ONE real voxel's exact phase (the voxel closest to
    # the bin's own median severity) - exact at that one point, possibly unrepresentative of the
    # rest. "lsq": each bin's curve is the per-timepoint circular mean of exp(i*phi) over EVERY
    # voxel in the bin (phi_rep(t) = angle(mean_v exp(i*phi_v(t)))) - this specifically minimizes
    # sum_v |exp(i*phi_v(t)) - exp(i*phi_rep(t))|^2 at each t, i.e. least squares in the domain
    # that actually matters (the complex signal), not raw phase. This is a SIMPLIFIED stand-in for
    # the literature's min-max/Chebyshev segmented-interpolation approach (Fessler & Sutton 2003) -
    # that method fits basis functions via an explicit worst-case error bound across the field's
    # whole distribution, which is a bigger architectural change; "lsq" here is a legitimate but
    # more modest least-squares improvement over "exact", not a full reimplementation of their
    # method. Do not describe results from "lsq" as reproducing Fessler & Sutton's own numbers.
    representative: str = "exact"

    bin_masks: Optional[torch.Tensor] = None       # (L, N) float {0,1}, assigned AFTER prepare()
    bin_phase_exp: Optional[torch.Tensor] = None   # (L, T) complex, exp(i*phi_l(t))
    severity: Optional[torch.Tensor] = None        # (N,) float, for diagnostics/reuse
    representative_voxel: Optional[torch.Tensor] = None   # (L,) long, for diagnostics (meaningless
                                                           # for representative="lsq" - no single
                                                           # voxel is "the" representative there)

    def prepare(self, phase_term, positions: torch.Tensor, t: torch.Tensor,
               severity: Optional[torch.Tensor] = None,
               mask: Optional[torch.Tensor] = None,
               phi_full_cpu: Optional[torch.Tensor] = None) -> "SegmentedPhaseTerm":
        device = positions.device if hasattr(positions, "device") else t.device
        n = positions.shape[0]

        # Real constraint, discovered the hard way (see this method's git history/
        # CG_RECON_STATUS.md): the phase-term classes used here do NOT generally support being
        # queried with an arbitrary SUBSET of positions. _MultiShotStaticOffResonancePhase
        # ignores its own "positions" argument outright and always returns its full stored
        # per-voxel map; GradientNonlinearityPhase caches its spatial basis matrix on first call
        # and assumes every subsequent call uses the SAME position count. A voxel-chunked
        # (N-subset) evaluation therefore silently produces wrong shapes/stale cached results for
        # at least two of the three real physics terms this is used for - it is not just slower,
        # it is INCORRECT. The actually-expensive, unavoidable part is GradientNonlinearityPhase's
        # own T-length requirement (len(t) must match its trajectory's sample count, so T can
        # never be chunked) - there is no way around evaluating a genuine (N, T) tensor for that
        # term at least once.
        #
        # So: call .phase() with the FULL positions/t exactly ONCE (CPU, not GPU - a one-time
        # setup cost, unlike forward/adjoint which run every CG iteration and need GPU speed; at
        # matrix=128 this is ~5.95 GB in float32, confirmed to OOM a 12GB GPU outright), then
        # reuse that SAME result via cheap indexing for every bin's representative curve below -
        # eliminating what used to be L+1 separate (and, for the terms above, silently incorrect)
        # .phase() calls down to exactly one correct one.
        # phi_full_cpu: pass a precomputed (N,T) CPU tensor to skip this call entirely - e.g.
        # find_n_segments() evaluates it ONCE and reuses it across every n_segments trial, rather
        # than paying this cost (expensive enough to OOM a GPU at matrix=128 - see below) once per
        # trial.
        if phi_full_cpu is None:
            positions_cpu = positions.cpu() if hasattr(positions, "cpu") else positions
            t_cpu = t.cpu() if hasattr(t, "cpu") else t
            phi_full_cpu = phase_term.phase(positions_cpu, t_cpu)   # (N, T), CPU, computed ONCE

        if severity is None:
            # Signed phase at the LAST sample, not RMS-over-t: RMS is sign-blind (+f and -f
            # off-resonance give identical RMS severity despite opposite-sign phase curves,
            # which would wrongly bin them together and substitute one voxel's curve for the
            # other's) - confirmed empirically to produce near-pi representation errors
            # regardless of segment count before this fix. Using the final sample's signed,
            # exact phase is the natural generalization of classical frequency-segmented
            # reconstruction, which bins by the SIGNED field value itself, not a magnitude proxy.
            severity = phi_full_cpu[:, -1].to(torch.float64)
        severity = severity.to(device=device, dtype=torch.float64)
        severity_cpu = severity.cpu()

        # Bin EDGES are chosen from the mask-restricted (e.g. brain-only) severity population
        # when a mask is given - background/air is forced to a degenerate, uninformative value
        # (e.g. exactly 0 Hz for B0, since the science pipeline masks it) and including it would
        # (a) for "quantile": waste bins resolving a population that doesn't matter for
        # reconstruction quality, (b) for "uniform": not change edges at all here since 0 already
        # sits inside the brain's own range, but is still wrong in general (a mask whose
        # background value falls OUTSIDE the in-mask range would otherwise distort it). ALL N
        # voxels (mask and background alike) are still binned/represented below - only the EDGE
        # statistics are mask-restricted.
        if mask is not None:
            mask_cpu = (mask.cpu() if hasattr(mask, "cpu") else torch.as_tensor(mask)).reshape(-1) > 0
            edge_severity_cpu = severity_cpu[mask_cpu]
            if edge_severity_cpu.numel() == 0:
                edge_severity_cpu = severity_cpu
        else:
            edge_severity_cpu = severity_cpu

        if self.binning == "quantile":
            edges_cpu = torch.quantile(edge_severity_cpu, torch.linspace(0.0, 1.0, self.n_segments + 1,
                                                                         dtype=torch.float64))
        elif self.binning == "uniform":
            edges_cpu = torch.linspace(edge_severity_cpu.min(), edge_severity_cpu.max(),
                                       self.n_segments + 1, dtype=torch.float64)
        elif self.binning == "adaptive":
            edges_cpu = _adaptive_bin_edges(phi_full_cpu, severity_cpu, edge_severity_cpu,
                                            max_segments=self.n_segments, tol=self.adaptive_tol)
        else:
            raise ValueError(
                f"Unknown binning {self.binning!r} (expected 'quantile', 'uniform', or 'adaptive')")
        edges_cpu[0] -= 1.0    # make the lowest/highest edges inclusive of the true extrema
        edges_cpu[-1] += 1.0

        # L: the actual number of bins produced. Equal to self.n_segments for "quantile"/"uniform"
        # (always build exactly n_segments+1 edges); for "adaptive" it is whatever the recursive
        # bisection converged to (<= self.n_segments, the cap - may stop earlier if adaptive_tol
        # is met first).
        L = edges_cpu.numel() - 1

        masks = torch.zeros(L, n, dtype=torch.float64, device=device)
        rep_voxel = torch.zeros(L, dtype=torch.long, device=device)
        rep_curves_cpu = torch.zeros(L, t.numel(), dtype=torch.float64)
        for l in range(L):
            in_bin = (severity_cpu > edges_cpu[l]) & (severity_cpu <= edges_cpu[l + 1])
            if not torch.any(in_bin):
                # Empty bin (can happen with "uniform" binning on a skewed severity
                # distribution) - give it a harmless representative voxel (voxel 0) and zero
                # mask, so it contributes nothing rather than raising.
                rep_voxel[l] = 0
                continue
            masks[l, in_bin.to(device)] = 1.0
            idx_in_bin = torch.nonzero(in_bin, as_tuple=True)[0]
            if self.representative == "exact":
                bin_sev = severity_cpu[idx_in_bin]
                median_target = torch.median(bin_sev)
                closest = idx_in_bin[torch.argmin(torch.abs(bin_sev - median_target))]
                rep_voxel[l] = closest.to(device)
                rep_curves_cpu[l] = phi_full_cpu[closest]   # indexing, not another .phase() call
            elif self.representative == "lsq":
                # Per-timepoint circular mean of exp(i*phi) over every voxel in the bin - the
                # least-squares-optimal single phase curve for THIS bin's exp(i*phi) at each t
                # (see class docstring). rep_voxel has no meaning here (no single voxel involved).
                rep_voxel[l] = idx_in_bin[0].to(device)
                mean_exp = torch.exp(1j * phi_full_cpu[idx_in_bin].to(torch.complex128)).mean(dim=0)
                rep_curves_cpu[l] = torch.angle(mean_exp)
            else:
                raise ValueError(
                    f"Unknown representative {self.representative!r} (expected 'exact' or 'lsq')")

        self.bin_masks = masks
        self.bin_phase_exp = torch.exp(1j * rep_curves_cpu.to(torch.complex128)).to(device)
        self.severity = severity
        self.representative_voxel = rep_voxel
        return self

    def max_abs_representation_error(self, phase_term, positions, t,
                                     mask: Optional[torch.Tensor] = None,
                                     phi_exact: Optional[torch.Tensor] = None) -> float:
        """Diagnostic only (expensive - do not call inside a CG loop): the true per-voxel exact
        phase minus this segmentation's piecewise-constant approximation, max over (r, t).

        "mask" (e.g. the brain mask) restricts which VOXELS the max is taken over - background/air
        voxels carry no real signal, so how well their phase is represented shouldn't drive
        whether a segment count is judged "good enough".

        "phi_exact": pass a precomputed (N,T) tensor (e.g. the SAME one passed to .prepare()'s own
        "phi_full_cpu") to skip recomputing phase_term.phase() here - find_n_segments() relies on
        this to evaluate the expensive .phase() call exactly ONCE total, not once per n_segments
        trial."""
        bin_masks_cpu = self.bin_masks.to(torch.float64).cpu()
        bin_phase_cpu = torch.angle(self.bin_phase_exp).to(torch.float64).cpu()
        if phi_exact is None:
            phi_exact = phase_term.phase(positions, t)
        phi_exact = phi_exact.to(torch.float64).cpu()
        phi_approx = bin_masks_cpu.T @ bin_phase_cpu
        # angle() wraps to (-pi,pi]; compare via the wrapped difference, not the raw one.
        diff = torch.remainder(phi_exact - phi_approx + torch.pi, 2 * torch.pi) - torch.pi
        abs_diff = torch.abs(diff)
        if mask is not None:
            mask_t = (mask.cpu() if hasattr(mask, "cpu")
                     else torch.as_tensor(mask)).reshape(-1) > 0
            abs_diff = abs_diff[mask_t]
        return float(torch.max(abs_diff))


def _adaptive_bin_edges(phi_full_cpu: torch.Tensor, severity_cpu: torch.Tensor,
                        edge_severity_cpu: torch.Tensor, max_segments: int,
                        tol: float) -> torch.Tensor:
    """
    Recursive-bisection bin edges: start with ONE bin spanning edge_severity_cpu's full range,
    repeatedly find whichever current bin has the largest internal representation error (using
    that bin's own "exact, nearest-to-median-severity voxel" curve - the cheapest honest per-bin
    error estimate available without fitting), and split THAT bin at its own population's median
    severity. Stops when the worst remaining bin's error is at or below "tol", or max_segments
    bins have been created, whichever comes first.

    Unlike uniform (equal RANGE) or quantile (equal POPULATION), this allocates resolution by
    ERROR directly - it should concentrate bins right where the field changes fastest (e.g. the
    edge of a susceptibility hotspot), rather than spreading them evenly across the whole range
    the way uniform binning does.

    O(max_segments^2) in bin-error evaluations (every iteration re-scores every current bin, not
    just the newly split ones) - fine for the segment counts this pipeline actually uses
    (<= 128ish), not optimized further given that scale.
    """
    lo = float(edge_severity_cpu.min())
    hi = float(edge_severity_cpu.max())
    edges = [lo, hi]

    def _bin_error_and_split(a: float, b: float):
        in_bin = (severity_cpu > a) & (severity_cpu <= b)
        if not torch.any(in_bin):
            return 0.0, None
        idx = torch.nonzero(in_bin, as_tuple=True)[0]
        bin_sev = severity_cpu[idx]
        median_target = torch.median(bin_sev)
        rep_idx = idx[torch.argmin(torch.abs(bin_sev - median_target))]
        rep_curve = phi_full_cpu[rep_idx]                      # (T,)
        phi_bin_exact = phi_full_cpu[idx]                      # (n_in_bin, T)
        diff = torch.remainder(phi_bin_exact - rep_curve.unsqueeze(0) + torch.pi,
                               2 * torch.pi) - torch.pi
        err = float(torch.max(torch.abs(diff)))
        # Split point: the bin's own median, UNLESS a huge tied population (e.g. background at
        # exactly 0) puts the median exactly on a or b - then this bin can't be split there at
        # all (every voxel on one side would be identical to the boundary), so fall back to the
        # bin's mean, which is pulled off the boundary by whatever non-degenerate tail exists.
        split = float(median_target)
        if not (a < split < b):
            split = float(bin_sev.mean())
        if not (a < split < b):
            split = None   # truly degenerate: every voxel in this bin shares one exact value
        return err, split

    unsplittable: set = set()   # bin indices whose error is real but cannot be split further
    while len(edges) - 1 < max_segments:
        errs = []
        for i in range(len(edges) - 1):
            if i in unsplittable:
                errs.append((-1.0, None))   # never chosen as "worst" again
                continue
            errs.append(_bin_error_and_split(edges[i], edges[i + 1]))
        worst_i = max(range(len(errs)), key=lambda i: errs[i][0])
        worst_err, split = errs[worst_i]
        if worst_err <= tol or worst_err < 0:
            break   # either under tolerance, or every remaining bin is unsplittable
        if split is None:
            unsplittable.add(worst_i)
            continue
        edges.insert(worst_i + 1, split)
        # Every bin index after the insertion point shifted up by one.
        unsplittable = {(i + 1 if i > worst_i else i) for i in unsplittable}

    return torch.tensor(sorted(edges), dtype=torch.float64)


def find_n_segments(phase_term, positions: torch.Tensor, t: torch.Tensor,
                    mask: Optional[torch.Tensor] = None, tol: float = 0.5,
                    binning: str = "uniform", n_min: int = 2, n_max: int = 256,
                    severity: Optional[torch.Tensor] = None):
    """
    The principled, data-driven way to pick a segment count (classical frequency-segmented
    off-resonance correction chooses L from a worst-case approximation-error bound, not a round
    number - see scripts/CG_RECON_STATUS.md's "future work" entry for references): doubles
    n_segments from n_min until max_abs_representation_error (mask-restricted - see that method's
    own docstring for why) drops to or below "tol" radians, or n_max is reached.

    This is "automatic" in the sense that it will find a valid segment count for ANY phase_term/
    field map/trajectory without a human picking a number - but it is also expensive (one full
    (N,T) .phase() evaluation per n_segments tried, same cost as max_abs_representation_error
    itself), so it is meant to be run ONCE per subject/field-map/trajectory combination (e.g. once
    during development, or once per new dataset), with the resulting n_segments then cached/used
    as a fixed PhysicsConfig.n_segments default for everyday runs - NOT re-run on every
    LinearMRIOperator.prepare() call. Re-run this explicitly whenever the subject, field map, or
    trajectory changes.

    Returns (n_segments, prepared SegmentedPhaseTerm at that count, achieved max error in rad) -
    the caller gets the already-prepared term back so it never needs to call .prepare() again at
    the chosen count.
    """
    positions_cpu = positions.cpu() if hasattr(positions, "cpu") else positions
    t_cpu = t.cpu() if hasattr(t, "cpu") else t
    # The expensive (N,T) phase evaluation, done ONCE total regardless of how many n_segments
    # values (or tolerances, across repeat calls) are tried - every prepare()/
    # max_abs_representation_error() call below reuses this SAME tensor instead of recomputing it.
    phi_full_cpu = phase_term.phase(positions_cpu, t_cpu)

    n = n_min
    seg = None
    err = float("inf")
    while True:
        seg = SegmentedPhaseTerm(n_segments=n, binning=binning).prepare(
            phase_term, positions, t, severity=severity, mask=mask, phi_full_cpu=phi_full_cpu)
        err = seg.max_abs_representation_error(phase_term, positions, t, mask=mask,
                                               phi_exact=phi_full_cpu)
        if err <= tol or n >= n_max:
            return n, seg, err
        n *= 2
