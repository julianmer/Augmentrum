"""
Time-segmented phase approximation (Noll, Meyer, Pauly & Nishimura 1991 "time-segmented"
off-resonance correction) - an alternative to segmented_phase.py's FREQUENCY/severity-segmented
approximation, not a replacement for it (see PhysicsConfig; this module is not yet wired into
LinearMRIOperator - validation first, operator integration is a separate, later step).

Structural difference from SegmentedPhaseTerm: that class bins VOXELS by a scalar severity metric
and uses one representative PHASE CURVE per bin, applied identically across the full trajectory
(independent of which time sample is being encoded). This class instead bins TIME SAMPLES into
segments and uses one representative EVALUATION TIME per segment, applied as a full-FOV phase
SCREEN to every voxel (independent of which voxel). The approximation error here comes purely
from treating phase as constant within a short time window, not from grouping dissimilar voxels
under one representative curve.

Why this matters beyond being "another option": segmented_phase.py's own PhysicsConfig docstring
documents a real limitation - binning by one scalar severity cannot jointly resolve the COMBINED
phase when several independently-varying sources (B0 + concomitant + GNL + GIRF) are superposed,
because two voxels with different individual contributions can land at the same combined severity
yet have very different true curves. Time-segmentation evaluates the TRUE combined phase exactly
at each segment's representative time, for every voxel simultaneously - there is no per-voxel
substitution step at all, so that specific failure mode cannot occur here. (This module itself is
still B0-only; extending it to the combined phase is future work, once this is validated.)

CRITICAL for this project's multi-shot trajectories: the B0/concomitant/GNL phase terms are
periodic-in-shot (see scripts/spatial_physics_ablation.py's _MultiShotStaticOffResonancePhase/
_MultiShotConcomitantPhase) - "t_local" resets to 0 at every shot boundary, a genuine
discontinuity. A segment that straddles a shot boundary would use one representative time to
stand in for samples whose true local time jumps discontinuously partway through the segment -
a large, spurious error with nothing to do with the real off-resonance physics. Segments are
therefore chosen PER-SHOT (dividing each shot's own local span into "segments_per_shot" equal
pieces, the SAME pattern repeated identically across all n_shots shots), never by naively
chunking the flattened global time axis - see `_per_shot_segment_bounds` and
`_naive_global_segment_bounds`.

2026-11-08 empirical note: this per-shot alignment is still correct and is kept (a tiny synthetic
counterexample confirms shot-boundary straddling CAN inflate error - see
scripts/ismrm/compare_time_segmentation.py's smoke-test history), but on the REAL trajectory it
turned out NOT to be the dominant effect - naive global chunking matched per-shot-aligned
chunking's worst-case error almost exactly at every total-segment-count tested (both coarse and
fine), because the real worst-case error is set by ordinary chunk-width-vs-phase-rate effects
(how much phase a chunk's full time span covers) which are comparable in magnitude to a genuine
boundary jump, not by misalignment specifically. Keep the per-shot safeguard anyway (it costs
nothing and is the provably-correct construction), but don't assume misalignment is the main
lever for accuracy here - segment COUNT is.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch


def _per_shot_segment_bounds(n_shots: int, samples_per_shot: int,
                             segments_per_shot: int) -> torch.Tensor:
    """
    Returns seg_of_sample: (T,) int64, the LOCAL segment index (0..segments_per_shot-1) every
    GLOBAL sample belongs to - an identical pattern repeated every shot, so no segment ever
    straddles a shot boundary.

    Raises if samples_per_shot is not evenly divisible by segments_per_shot, rather than silently
    leaving a short/long last segment per shot.
    """
    if samples_per_shot % segments_per_shot != 0:
        raise ValueError(
            f"samples_per_shot={samples_per_shot} is not evenly divisible by "
            f"segments_per_shot={segments_per_shot} - choose a segments_per_shot that divides "
            f"evenly (see divisors of samples_per_shot) rather than silently leaving an uneven "
            f"last segment per shot.")
    chunk_len = samples_per_shot // segments_per_shot
    local_idx = torch.arange(samples_per_shot)
    seg_of_local = torch.clamp(local_idx // chunk_len, max=segments_per_shot - 1)
    return seg_of_local.repeat(n_shots)


def _naive_global_segment_bounds(T: int, n_segments: int) -> torch.Tensor:
    """
    Deliberately NOT used for any real encoding - this is the shot-UNAWARE chunking (equal
    divisions of the flattened global sample index, ignoring shot structure entirely), kept only
    so the comparison script can show numerically why per-shot alignment matters instead of just
    asserting it.
    """
    edges = torch.linspace(0, T, n_segments + 1).round().long()
    seg_of_sample = torch.zeros(T, dtype=torch.long)
    for l in range(n_segments):
        seg_of_sample[edges[l]:edges[l + 1]] = l
    return seg_of_sample


def divisors(n: int) -> list:
    """All positive divisors of n, ascending - used to pick valid segments_per_shot candidates
    for a given trajectory's samples_per_shot without guessing numbers that happen to divide it."""
    return sorted(d for d in range(1, n + 1) if n % d == 0)


@dataclass
class TimeSegmentedPhaseTerm:
    """
    Time-segmented approximation for ANY phase term (or _SumPhaseTerms combination) implementing
    ".phase(positions, t) -> (N,T)". Call `.prepare(...)` once, then
    `.max_abs_representation_error(...)` to validate - this class does not itself touch
    LinearMRIOperator's forward/adjoint; that integration is a separate, later step once the
    approximation error here is validated against the real B0 map/trajectory (and, for a
    multi-term combination, the real concomitant/GNL/GIRF content too).

    2026-11-08 correctness note: an earlier version of this class computed only
    "segments_per_shot" representative values (from shot 0) and reused them identically across
    every shot, reasoning that the shot-reset pattern is identical every shot. That is true for
    B0 (phase depends only on fixed voxel position and periodic local time - see
    scripts/spatial_physics_ablation.py's _MultiShotStaticOffResonancePhase) but FALSE for
    concomitant/GNL/GIRF phase, which depend on each shot's own gradient waveform / k-space
    trajectory - different per shot, since each shot traces a different spiral interleaf (see
    _MultiShotConcomitantPhase). Reusing shot 0's value for every other shot gave ~pi error for
    the COMBINED phase even at full resolution (segments_per_shot == samples_per_shot, where
    there is no approximation left to make) - caught via exactly that smoke test, not assumed.
    Fixed by computing one representative value per (shot, local segment) pair - n_shots *
    segments_per_shot distinct values, not just segments_per_shot. This subsumes the B0-only case
    without changing its results (B0's shots happen to share identical values anyway, just
    computed honestly now instead of assumed).
    """
    segments_per_shot: int
    representative: str = "center"   # "center" (segment midpoint local time) is the only option
                                     # for now - min-max/optimal temporal interpolation (the
                                     # analogue of segmented_phase.py's "lsq" upgrade) is future
                                     # work, not implemented here yet.

    global_seg_of_sample: Optional[torch.Tensor] = field(default=None, init=False)  # (T,) int64,
                                                                                    # 0..n_shots*segments_per_shot-1
    phi_representative: Optional[torch.Tensor] = field(default=None, init=False)   # (N, n_shots*segments_per_shot)

    def prepare(self, phase_term, positions: torch.Tensor, t: torch.Tensor, n_shots: int,
               samples_per_shot: int, dt_s: float,
               phi_full_cpu: Optional[torch.Tensor] = None) -> "TimeSegmentedPhaseTerm":
        if self.representative != "center":
            raise NotImplementedError(f"representative={self.representative!r} not implemented - "
                                      f"only 'center' exists so far (see class docstring)")
        device = positions.device
        local_seg_of_sample = _per_shot_segment_bounds(n_shots, samples_per_shot,
                                                       self.segments_per_shot)   # (T,), 0..segments_per_shot-1

        chunk_len = samples_per_shot // self.segments_per_shot
        center_offset = chunk_len // 2   # nearest-sample-to-center, not the chunk's first sample -
                                         # the "exact" convention (snap to an actual data point,
                                         # like segmented_phase.py's own nearest-to-median-voxel
                                         # representative) rather than interpolating a continuous
                                         # value that phi_full_cpu doesn't actually provide.

        # GLOBAL representative column per sample = shot_index*segments_per_shot + local_segment -
        # a distinct representative value for every (shot, local segment) pair, not just
        # segments_per_shot total (see class docstring for why this is required in general).
        shot_of_sample = torch.arange(n_shots).repeat_interleave(samples_per_shot)   # (T,)
        self.global_seg_of_sample = (shot_of_sample * self.segments_per_shot
                                     + local_seg_of_sample).to(device)

        if phi_full_cpu is None:
            phi_full_cpu = phase_term.phase(positions.cpu(), t.cpu())   # (N, T) - callers should
                                                                        # normally precompute and
                                                                        # pass this in once (same
                                                                        # cost-avoidance rationale
                                                                        # as segmented_phase.py's
                                                                        # own phi_full_cpu param)

        # One representative GLOBAL sample index per (shot, local segment) pair: shot s's own
        # chunk j is centered at global index s*samples_per_shot + j*chunk_len + center_offset.
        shots = torch.arange(n_shots).repeat_interleave(self.segments_per_shot)
        locals_ = torch.arange(self.segments_per_shot).repeat(n_shots)
        rep_global_idx = shots * samples_per_shot + locals_ * chunk_len + center_offset   # (n_shots*segments_per_shot,)
        self.phi_representative = phi_full_cpu[:, rep_global_idx].to(device)   # (N, n_shots*segments_per_shot)
        return self

    def phase_screen(self, shot_idx: int, local_segment_idx: int) -> torch.Tensor:
        """(N,) full-FOV phase screen for shot `shot_idx`'s local segment `local_segment_idx`."""
        return self.phi_representative[:, shot_idx * self.segments_per_shot + local_segment_idx]

    def max_abs_representation_error(self, phase_term, positions: torch.Tensor, t: torch.Tensor,
                                     phi_exact: Optional[torch.Tensor] = None) -> float:
        device = positions.device
        if phi_exact is None:
            phi_exact = phase_term.phase(positions.cpu(), t.cpu())
        phi_exact = phi_exact.to(device)
        phi_approx = self.phi_representative[:, self.global_seg_of_sample]   # (N, T) - gather, not recompute
        diff = torch.remainder(phi_exact - phi_approx + torch.pi, 2 * torch.pi) - torch.pi
        return float(torch.max(torch.abs(diff)))


def _stratified_training_voxels(severity_cpu: torch.Tensor, mask: Optional[torch.Tensor],
                                n_training_voxels: int) -> torch.Tensor:
    """
    Picks n_training_voxels voxel indices spread across QUANTILES of severity (same severity
    definition as segmented_phase.py: final-sample phase value) - covering the actual dynamic
    range of field values present, the same intent as the classical min-max method's "fit over
    the expected frequency range" but using the REAL population instead of an idealized uniform
    range. Mask-restricted the same way segmented_phase.py restricts bin edges, so background/
    noise voxels outside the brain don't waste the (small) training budget.
    """
    pool = torch.arange(severity_cpu.numel())
    if mask is not None:
        mask_cpu = mask.to(torch.bool).cpu()
        if mask_cpu.any():
            pool = pool[mask_cpu]
    sev_pool = severity_cpu[pool]
    order = torch.argsort(sev_pool)
    n = min(n_training_voxels, order.numel())
    quantile_pos = torch.linspace(0, order.numel() - 1, n).round().long()
    return pool[order[quantile_pos]]


@dataclass
class MinMaxTimeSegmentedPhaseTerm:
    """
    Standard time-segmented off-resonance correction (Noll, Meyer, Pauly & Nishimura 1991; Man,
    Pauly & Macovski 1997; the "min-max" refinement of Sutton, Noll & Fessler 2003) - this is
    what published fast implementations actually use, NOT TimeSegmentedPhaseTerm's
    nearest-neighbor assignment above.

    Instead of hard-assigning each time sample to its nearest of L fixed segment times (which
    needs enormous L to converge - see TimeSegmentedPhaseTerm's own validated 45,400-segment
    result), this solves a small per-shot LEAST-SQUARES problem for interpolation coefficients
    b_l(t) such that

        exp(i*phi(r,t)) ~= sum_l b_l(t) * exp(i*phi(r,t_l))

    holds well simultaneously across a representative SAMPLE of real per-voxel phase curves (not
    an idealized parametric frequency range - the classical derivation assumes phi(r,t)=2*pi*f(r)*t
    and fits over f in [f_min,f_max], which this generalizes by fitting directly against actual
    phi(r,:) curves sampled from the real field/trajectory, so it applies unchanged to the general
    combined phase too, not just pure B0). This is what lets published implementations use L on
    the order of 4-20 per shot/readout instead of thousands - the win is FEWER segments, not
    cheaper individual NUFFT calls (every segment still needs a full-trajectory NUFFT, exactly
    like segmented_phase.py's own frequency-segmented approach - see CG_FITTING_STATUS.md's
    2026-11-08 entry on why TimeSegmentedPhaseTerm's disjoint-subset design doesn't match how the
    literature actually achieves speed).

    Solved independently PER SHOT, not shared across shots: shots can have genuinely different
    phase content for the combined term (see TimeSegmentedPhaseTerm's own correctness note on
    this exact point), so A and the fit are rebuilt per shot rather than reused - cheap, since
    each per-shot fit is one small (L x K) pseudo-inverse.
    """
    n_segments_per_shot: int
    n_training_voxels: int = 200

    rep_local_idx: Optional[torch.Tensor] = field(default=None, init=False)   # (L,) local sample
                                                                              # index per segment
    coeffs: Optional[torch.Tensor] = field(default=None, init=False)   # (n_shots, L, samples_per_shot) complex
    phi_screens_full: Optional[torch.Tensor] = field(default=None, init=False)   # (N, n_shots, L) real

    def prepare(self, phase_term, positions: torch.Tensor, t: torch.Tensor, n_shots: int,
               samples_per_shot: int, dt_s: float, mask: Optional[torch.Tensor] = None,
               phi_full_cpu: Optional[torch.Tensor] = None,
               fit_device: Optional[torch.device] = None,
               lambda_reg: float = 1e-6) -> "MinMaxTimeSegmentedPhaseTerm":
        """
        Natively BATCHED across shots (a `for s in range(n_shots)` Python loop made this ~14x
        slower than necessary - 200 shots x 7 L-values x 2 terms = 2800 individual small solves,
        each paying its own dispatch overhead - caught when a real validation run took 14+
        minutes without finishing). `fit_device` defaults to GPU when available since these are
        small matrices (K~hundreds, L~tens) that batch efficiently there.

        Solved via a TRUNCATED-SVD pseudo-inverse (singular values below `lambda_reg * sigma_max`
        are zeroed rather than inverted), not a raw `lstsq`/pinv call and not Tikhonov damping -
        both were tried and measured to be wrong for this problem (2026-11-08, see git history
        for the full trail): raw lstsq is fine for a single shot/L in isolation but wildly
        non-monotonic across L for the combined (B0+concomitant+GNL+GIRF) phase (0.96 at L=8, back
        up to 2.85 at L=24) because A's condition number explodes with L (measured: ~31 at L=8 to
        ~4e9 at L=32) - classic ill-conditioning. Tikhonov (A^H A + lambda I) fixes that but
        introduces a NEW problem: B0's own matrix is ALSO severely rank-deficient beyond L~16
        (eigmin goes slightly negative, i.e. numerically zero - expected and benign, since B0
        phase is an exactly linear function of time per voxel, so sampling it beyond ~16 points
        just resamples the same 1-parameter family). Tikhonov assigns those exactly-zero
        directions a specific NONZERO coefficient (1/lambda), producing a persistent bias floor
        (B0 degraded from 0.000002 to 0.05-0.17 depending on how lambda was scaled) instead of the
        clean zero weight the true minimum-norm solution needs there. Truncated SVD reproduces
        lstsq's good behavior for B0 (cleanly-zero directions get cleanly excluded) while ALSO
        handling the combined phase's smoothly-decaying ill-conditioning (small-but-nonzero
        singular values past the threshold get excluded too, preventing them from amplifying
        noise into wild held-out extrapolation error).
        """
        device = positions.device
        L = self.n_segments_per_shot
        if phi_full_cpu is None:
            phi_full_cpu = phase_term.phase(positions.cpu(), t.cpu())   # (N, T)

        # L evenly spaced LOCAL sample indices spanning one shot's own duration - no longer
        # constrained to evenly divide samples_per_shot (unlike TimeSegmentedPhaseTerm's
        # nearest-neighbor chunking), since the LS fit doesn't need exact chunk boundaries at all.
        self.rep_local_idx = torch.round(
            torch.linspace(0, samples_per_shot - 1, L)).long().clamp(0, samples_per_shot - 1)

        severity_cpu = phi_full_cpu[:, -1]   # same severity definition as segmented_phase.py
        training_voxels = _stratified_training_voxels(severity_cpu, mask, self.n_training_voxels)
        K = training_voxels.numel()

        if fit_device is None:
            fit_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        # (K, T) -> (K, n_shots, samples_per_shot) -> (n_shots, K, samples_per_shot): one batch
        # element per shot, all built with plain reshapes/permutes (no copy loop).
        phi_train = phi_full_cpu[training_voxels].reshape(K, n_shots, samples_per_shot)
        phi_shot_all = phi_train.permute(1, 0, 2).to(fit_device)        # (n_shots, K, samples_per_shot)

        A_all = torch.exp(1j * phi_shot_all[:, :, self.rep_local_idx])  # (n_shots, K, L)
        Y_all = torch.exp(1j * phi_shot_all)                            # (n_shots, K, samples_per_shot)

        # 2026-11-08, same day again, THIRD pass: Tikhonov (damping every eigenvalue by +lambda,
        # scaled either by K or by each matrix's own eigmax) turned out to be the wrong TOOL, not
        # just the wrong scale. Measured directly: B0's own matrix is ALSO severely rank-deficient
        # beyond L~16 (eigmin goes slightly NEGATIVE - i.e. numerically zero - at L=16+), which is
        # EXPECTED and BENIGN - B0 phase is an exactly linear function of time per voxel, so
        # sampling it at more than ~16 points just resamples the same 1-parameter family, adding
        # genuinely redundant (not wrong) directions. The original unregularized `torch.linalg.
        # lstsq` handled this correctly (its SVD-based solver cleanly assigns ZERO weight to
        # exactly-zero directions, giving the true minimum-norm exact fit - hence B0's excellent
        # 0.000002 result). Tikhonov instead assigns those same zero directions a specific NONZERO
        # coefficient (1/lambda), which is exactly the persistent 0.05-0.17 bias floor measured on
        # B0 with either a fixed or an eigmax-adaptive lambda - not a tuning problem, a wrong-tool
        # problem. Truncated-SVD regularization (zero out singular values below a relative
        # threshold, rather than damp every one) is the right tool: it reproduces lstsq's good
        # behavior for B0 (cleanly-zero directions get cleanly excluded) while ALSO handling the
        # combined phase's more continuous, smoothly-decaying ill-conditioning (small-but-nonzero
        # singular values past the threshold get excluded too, preventing them from amplifying
        # noise into wild held-out extrapolation error the way raw inversion did).
        U, S, Vh = torch.linalg.svd(A_all, full_matrices=False)   # U:(n_shots,K,L) S:(n_shots,L) Vh:(n_shots,L,L)
        smax = S[:, :1]                                           # (n_shots,1) - S is sorted descending
        keep = S > lambda_reg * smax                              # (n_shots, L) bool
        S_inv = torch.where(keep, 1.0 / S, torch.zeros_like(S))   # (n_shots, L)
        UhY = U.conj().transpose(-2, -1) @ Y_all                  # (n_shots, L, samples_per_shot)
        coeffs = Vh.conj().transpose(-2, -1) @ (S_inv.unsqueeze(-1) * UhY)   # (n_shots, L, samples_per_shot)

        self.coeffs = coeffs.to(device)

        # Full-voxel (not just the K training voxels used to FIT coeffs above) representative
        # phase screens - needed by an actual forward/adjoint operator, where every voxel
        # participates in encoding. Cheap: a plain gather from phi_full_cpu, already computed.
        global_rep_idx = (torch.arange(n_shots).unsqueeze(1) * samples_per_shot
                         + self.rep_local_idx.unsqueeze(0))              # (n_shots, L)
        N = phi_full_cpu.shape[0]
        self.phi_screens_full = phi_full_cpu[:, global_rep_idx.reshape(-1)].reshape(
            N, n_shots, L).to(device)                                   # (N, n_shots, L)
        return self

    def max_abs_complex_error(self, phase_term, positions: torch.Tensor, t: torch.Tensor,
                              n_shots: int, samples_per_shot: int,
                              phi_exact: Optional[torch.Tensor] = None,
                              mask: Optional[torch.Tensor] = None) -> float:
        """
        Worst-case error in the COMPLEX EXPONENTIAL itself (|exp(i*phi_true) - Y_approx|), not a
        phase-only metric - the fitted coefficients are a general linear combination (not
        unit-modulus), so comparing raw phase differences the way TimeSegmentedPhaseTerm does
        would not reflect what actually propagates into the k-space data. Evaluated against ALL
        (mask-restricted) voxels, not just the n_training_voxels used to FIT the coefficients -
        a genuine held-out/generalization check, since the fitted b_l(t) depend only on time, not
        on which voxel they're later applied to.
        """
        device = positions.device
        if phi_exact is None:
            phi_exact = phase_term.phase(positions.cpu(), t.cpu())
        phi_exact = phi_exact.to(device)
        N = phi_exact.shape[0]
        voxel_idx = torch.arange(N, device=device)
        if mask is not None:
            mask_dev = mask.to(torch.bool).to(device)
            if mask_dev.any():
                voxel_idx = voxel_idx[mask_dev]

        # Batched across SHOTS (n_shots~200, cheap) via torch.bmm, chunked over VOXELS (Nv could
        # be many thousands of mask-restricted voxels - an all-at-once (n_shots, Nv, samples_per_
        # shot) complex128 tensor would be tens of GB at realistic sizes, so this still loops, but
        # over voxel chunks, not shots x L x terms like the old per-shot lstsq loop did - each
        # chunk's actual error computation is one batched bmm, not n_shots separate small ones.
        phi_exact_voxels = phi_exact[voxel_idx]                              # (Nv, T)
        Nv = phi_exact_voxels.shape[0]
        chunk = max(1, min(Nv, 2000))
        worst = 0.0
        for start in range(0, Nv, chunk):
            phi_chunk = phi_exact_voxels[start:start + chunk].reshape(-1, n_shots, samples_per_shot)
            phi_shot_all = phi_chunk.permute(1, 0, 2)                        # (n_shots, Nc, samples_per_shot)
            A_all = torch.exp(1j * phi_shot_all[:, :, self.rep_local_idx])   # (n_shots, Nc, L)
            y_true_all = torch.exp(1j * phi_shot_all)                        # (n_shots, Nc, samples_per_shot)
            y_approx_all = torch.bmm(A_all, self.coeffs)                     # (n_shots, Nc, samples_per_shot)
            err = float(torch.max(torch.abs(y_true_all - y_approx_all)))
            worst = max(worst, err)
        return worst
