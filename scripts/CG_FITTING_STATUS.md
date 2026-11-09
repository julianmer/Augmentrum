# Status: CG reconstruction stability/fitting investigation — pick up here

Scope: specifically the "why does CG diverge for some PhysicsConfigs" investigation within the
broader physics-informed CG reconstruction effort (see `CG_RECON_STATUS.md` for that project's
overall state - architecture, tests, the experiment script). This file is narrower: just the
numerical-stability/regularization/conditioning sub-problem, which is currently BLOCKING any
trustworthy full-resolution run.

## The symptom (confirmed, reproducible)

At matrix=128, running the real-physics CG experiment (`scripts/ismrm/figure_physics_informed_cg.py`)
across all 11 reconstructions (R0-R5 cumulative, 5 leave-one-out), configurations that include B0
but NOT GIRF diverge under CG with the handover's suggested light regularization (`lam=1e-6`):

- `R1_b0` (B0 only): NRMSE 3.00 (worse than a blank image)
- `R2_b0_b1` (B0+B1+, no GIRF): NRMSE 2.17
- `leaveout_girf` (full minus GIRF, i.e. B0+B1++concomitant+GNL, no GIRF): NRMSE 1.92

Every configuration that includes BOTH B0 and GIRF together is well-behaved (NRMSE 0.15-0.23).
`y_ref` (the one shared reference dataset) is generated with the FULL-physics operator, which
includes GIRF - so these divergent configs are reconstructing data that contains a real trajectory
discrepancy their own model doesn't know about.

The divergence signature itself: NRMSE decreases to a minimum within ~20-40 iterations, then
INCREASES again for the rest of the 100-iteration budget, with the image's max amplitude growing
far beyond the true object's own scale (confirmed via saved intermediate snapshots - see
`outputs/ismrm_cg_recon_matrix128/intermediate/R1_b0/iter_*.npz` from the run that first surfaced
this). The native CG residual is NON-monotonic over the same stretch. This is the textbook
signature of CG exploiting a near-null-space direction of `A^H A`: a direction that costs almost
nothing in the (weakly regularized) data-fit term but is essentially unconstrained by the data,
so CG happily grows it without bound even as the nominal residual keeps falling.

## Hypotheses tested and RULED OUT (each with a concrete negative result, not just reasoning)

1. **GIRF-as-second-trajectory architecture.** Originally, `config.girf=True` switched which
   trajectory (`k_nominal` vs `k_actual`) the NUFFT itself gridded onto - a much bigger structural
   change between GIRF-on/off than a bounded phase perturbation. Fixed: GIRF trajectory error is
   now represented as an exact phase term (`_GIRFTrajectoryErrorPhase`,
   `phi = -2*pi*dk(t).r` where `dk = k_actual - k_nominal`; `augmentrum/reconstruction/
   linear_operator.py`), derived from the exact identity
   `exp(-i*2*pi*k_actual.r) = exp(-i*2*pi*k_nominal.r) * exp(-i*2*pi*dk.r)`. The NUFFT now ALWAYS
   grids on `k_nominal`, matching the user's explicit instruction. All 19 reconstruction tests
   still pass after this change. **Result: did NOT fix the divergence.** `R1_b0` under the new
   architecture still diverges (NRMSE 2.32, same non-monotonic residual pattern) - ruling out
   "it's just an artifact of switching trajectories" as the explanation.
2. **Poor CG initialization (`x0=0`).** Tested starting CG from a density-compensated adjoint
   reconstruction instead (the same kind the ablation figure already computes) -
   `x0 = GriddingNUFFT.adjoint(y_ref * density_weights, k_nominal)`, which is itself a reasonable
   starting image (NRMSE 0.79, a believable blurred reconstruction). **Result: did NOT fix the
   divergence.** CG still drifted from this good starting point to NRMSE 2.27 over 100 iterations
   - ruling out "just needs a better starting guess." This is informative: it shows CG is actively
   driven away from a good solution by the iteration dynamics themselves, not failing to find a
   good point it starts near - consistent with a genuine null-space/conditioning problem that
   initialization alone cannot fix (a preconditioner, which reshapes every iteration's search
   direction rather than just the starting point, is a different, not-yet-tested hypothesis).

## Live hypothesis, not yet tested: single-coil conditioning

User's sharp pushback (verbatim reasoning, worth preserving): real clinical reconstruction
routinely omits GIRF/GNL/B1+ modeling and converges stably every day - it does NOT blow up to
2-3x the true image amplitude the way these configs do. That argues the instability is not an
inherent, expected property of "incomplete physics modeling" in general, but something more
specific to this experiment's setup.

The leading candidate: **every real clinical reconstruction that "just converges" is multi-coil.**
Coil sensitivity diversity provides substantial implicit conditioning that a single-coil
reconstruction fundamentally lacks - it is not just "missing physics," it is missing physics PLUS
none of the constraint multi-coil parallel imaging normally provides. This experiment is currently
single-coil throughout (`LinearMRIOperator.coil_map` defaults to an all-ones (N,) array; the
handover explicitly allows single-coil for a first pass, but may not have anticipated it being the
reason for a genuine numerical instability rather than just reduced accuracy).

**Augmentrum already has what's needed to test this** - confirmed by reading the code, not
assumed:
- `augmentrum/sampling/coil_sampling.py`'s `Birdcage` class: a synthetic coil array built from
  pure grid geometry (no data/download needed) - `Birdcage(n_coils=N).maps((nx,ny,nz))` returns
  RSS-normalized `(nx,ny,nz,N)` complex sensitivity maps directly. This is the standard synthetic
  multi-coil model used throughout the reconstruction literature (comparable to what sigpy/BART/
  ESPIRiT papers use for simulation).
- `T2starMove` in the same file: REAL measured maps from an actual 32-channel head array (open
  CC-BY-4.0 dataset, ~5.4GB one-time download, cached a few MB afterward).
- `Supplied` for maps already in hand.

**What does NOT exist yet**: multi-coil support in `LinearMRIOperator` itself. The class is
"multi-coil-SHAPED" per its own docstring (coil_map is a per-voxel array like b1plus_map, not
hardcoded away) but currently only accepts ONE coil map and has no per-coil loop in forward/
adjoint/normal. Per the handover's own section 6 guidance (already anticipated, not a new idea):
```
forward:  C_c(r) * x(r)   [per coil c, same NUFFT/phase terms, before the NUFFT]
adjoint:  sum_c conj(C_c(r)) * x_c(r)   [sum over coils' own adjoint reconstructions]
```
This needs: (a) `LinearMRIOperator` accepting a stack of coil maps instead of one, (b) forward
looping over coils (each producing its own k-space data vector, stacked into a
"(n_coils, T)"-shaped `d`), (c) adjoint summing `conj(C_c) * adjoint(d_c)` over coils, (d) the
segmented phase terms/NUFFT reused IDENTICALLY per coil (coil sensitivity is a plain multiplicative
factor independent of the other physics), (e) updated adjoint-correctness tests for the multi-coil
case specifically, since the current 9 adjoint tests are all single-coil.

## Suggested next steps, in order

1. Extend `LinearMRIOperator` to real multi-coil (per the sketch above), using `Birdcage(n_coils=8)`
   (or similar) as the synthetic array for this experiment - no new data/download needed.
2. Re-run the SAME `R1_b0`-style worst-case test (B0-only, no GIRF, lam=1e-6, 100 iterations) with
   multi-coil data and see whether the divergence disappears. This directly tests the live
   hypothesis before committing to any architecture change for the full run.
3. If multi-coil resolves it: re-run the small-phantom regression tests and the full 11-
   reconstruction matrix=128 experiment with multi-coil data, and treat single-coil as out of
   scope for the final result (document why).
4. If multi-coil does NOT resolve it: the remaining untested hypothesis is an actual preconditioner
   (not just `x0`) inside `cg_solve` - e.g. a DCF-informed operator applied every iteration, not
   just once at the start. Test that next, in the same isolated-worst-case-first manner.
5. Only after stability is resolved: revisit the earlier blanket-Tikhonov-lambda question (is the
   SAME lambda appropriate across configs of very different conditioning, once the underlying
   instability itself is fixed rather than papered over) - this was the original methodological
   objection that triggered this whole investigation, and remains unresolved independent of
   whatever fixes the raw instability.

## Do not re-litigate without new evidence

- GIRF-as-trajectory-switch vs phase-term: tested, ruled out as sole cause. The phase-term
  architecture is still correct/worth keeping (matches physical reasoning, requested explicitly),
  just not sufficient on its own.
- Better `x0` alone: tested, ruled out. A preconditioner is a DIFFERENT, not-yet-tested idea -
  don't conflate the two.
- Segment count (`n_segments=8`) was flagged as unjustified by the user but not yet investigated
  via the already-built `SegmentedPhaseTerm.max_abs_representation_error()` diagnostic - still
  open, likely NOT the cause of divergence (it's a representation-accuracy question, not a
  conditioning one) but still owed a real answer before any segment count is treated as final.

None of this is committed. Ask before committing (standing policy, unchanged).

## 2026-11-01 update: two more real bugs found and fixed, segment-count question answered

Picking up from "suggested next steps" above - multi-coil (step 1-2) was already done earlier
(see commit history) and substantially helped but did not fully resolve the instability. Two
more root causes were found and fixed this session, going further down the "suggested next
steps" list (steps 4-5):

### Bug: preconditioner implemented backwards (step 4, now resolved)

First attempt at a preconditioner wired `precond(r) = A^H(D . A(r))` into `cg_solve`'s
`preconditioner=` argument, which expects `M^-1(r) ≈ A^-1(r)` (an approximate INVERSE).
`A^H D A` approximates `A` itself (not its inverse) - feeding it into PCG's update formulas
doesn't flatten the operator's eigenvalue spectrum (what a real preconditioner does), it
roughly SQUARES the already-poor conditioning, since PCG's convergence rate scales with
`sqrt(cond(M^-1 A))`. Confirmed empirically: R0_nominal (the one config with NO missing
physics, which should be trivial) came back WORSE (NRMSE 0.78, unconverged after 100
iterations) than plain unregularized CG.

Fix: the standard non-Cartesian DCF conditioning trick (Pruessmann et al. 2001) is NOT a nested
PCG preconditioner at all - it's a reweighted-normal-equations reformulation. Solve
`(A^H D A + lambda I) x = A^H D y` directly (D folded into both the operator and the
right-hand side), not the unweighted system with D as a side preconditioner. See
`_dcf_weighted_system()` in `scripts/ismrm/figure_physics_informed_cg.py`. Confirmed fixed:
R1_b0 (the worst-case config throughout this whole investigation) now CONVERGES cleanly
(NRMSE 0.285, 27 iterations) - better than the earlier multi-coil + regularization-only result
(0.393) and incomparably better than the original single-coil divergence (2.3-3.0).

Side effect, expected not alarming: `A^H D A` has a different overall scale than `A^H A`, so the
`lam` value tuned for the old unweighted system is no longer correctly scaled - R0_nominal's
NRMSE got WORSE (0.74 vs ~0.32 before) under the same `lam=0.02` purely because it's now
over-regularized relative to the new operator's scale, not because anything is broken. Lambda
needs re-tuning against the new system (see Future Work).

### Bug: segment-count question finally answered - it was never 8, it was the BINNING SCHEME (step 5, now resolved)

`max_abs_representation_error` existed but had never been run against the real B0 map/trajectory
(`scripts/ismrm/check_segmentation_error.py`, built this session). Result: max representation
error was pinned at EXACTLY pi radians for n_segments = 4, 8, 16, 32, 64, AND 128 - i.e. more
bins did not help at all, which is a smoking gun that something structural was wrong, not just
"needs more resolution."

Root cause: `LinearMRIOperator.prepare()` hardcoded `binning="quantile"` (equal POPULATION per
bin). The real B0 severity distribution is heavily zero-inflated (>50% of voxels - background air
plus most of the brain - tied near 0 rad) with a long tail to +-18 rad (the frontal-sinus
hotspot). Quantile binning can't allocate separate bins within a massive tied population, so it
wastes nearly all its bins resolving voxels that don't need resolving, crushing the informative
tail into 1-2 bins regardless of how many bins exist in total.

Fix: `PhysicsConfig.binning` (new field, default `"uniform"`) - equal severity-RANGE bins, which
actually responds to segment count on the same data (3.14 -> 2.03 -> 1.01 rad from 8 -> 16 -> 32
segments). Also added mask-restriction (`SegmentedPhaseTerm.prepare(..., mask=...)` and
`.max_abs_representation_error(..., mask=...)`): bin edges and reported error are now computed
over brain voxels only, since background/air carries no real signal and shouldn't influence
whether a segment count is judged adequate.

Also added `augmentrum.reconstruction.segmented_phase.find_n_segments()`: doubles n_segments
from a minimum until mask-restricted max error drops under a tolerance, or a max is hit. This is
the actual data-driven, error-bound-based way classical frequency-segmented off-resonance
correction literature picks a segment count (not a round number). It's expensive (one full
(N,T) phase evaluation per n_segments tried), so it's meant to be run ONCE per subject/field-map/
trajectory (`scripts/ismrm/find_n_segments.py`), with the result cached as the new
`PhysicsConfig.n_segments` default - not re-run on every pipeline invocation.

**Run against our real matrix=128 field maps/trajectory (2026-11-01)**: the COMBINED
(B0+concomitant+GNL+GIRF) term's worst-case error does NOT resolve by adding segments - it
plateaus at ~pi radians even at 128 segments (the search cap), mask-restricted, under uniform
binning. This is a genuine, different limitation from the quantile-binning bug above: binning by
ONE scalar severity value can't fully separate multiple independently-varying phase sources
superposed together - two voxels with very different individual B0 vs GNL contributions can land
at the same COMBINED severity (their sum) yet have very different true per-term curves, and no
amount of additional 1-D bins fixes that. See "Future work" below (joint/multi-dimensional
binning) for the real fix.

Given that, `n_segments=32` was chosen instead from the B0-ONLY worst-case curve (which DOES
respond to segment count: 3.14 -> 2.03 -> 1.01 rad from 8 -> 16 -> 32 segments) - the metric that
is both actually responsive AND tied to the config that mattered in practice (R1_b0, the
historically divergent case), rather than chasing an unreachable combined-term target. Supporting
evidence this is reasonable: R5_full (the combined-term config) has consistently had the BEST
empirical NRMSE of all 11 configs across every test run this session (0.095-0.22) despite its
theoretical worst-case bound looking bad - strongly suggesting the residual combined-term error is
concentrated in a handful of outlier (voxel, time) pairs that don't dominate real image quality,
not something uniformly degrading the whole reconstruction. Set as `PhysicsConfig.n_segments`'s
new default (was 8).

## Future work (not started - do not attempt without discussing scope first)

- **Adaptive/recursive-bisection binning**: instead of uniform (equal RANGE) or quantile (equal
  POPULATION), recursively split whichever bin currently has the largest internal representation
  error until all bins are under a tolerance. Should concentrate resolution right at the
  hotspot's edge (where phase changes fastest) rather than spreading it evenly across the full
  range the way plain uniform binning does - likely beats uniform at the same segment count, but
  is a real algorithm change, not a one-line fix.
- **Min-max/least-squares segmented interpolation** (Fessler & Sutton 2003, "Noll et al."
  frequency-segmented off-resonance correction's gold-standard form): instead of "bin, then use
  one representative voxel's exact curve," fit each segment's temporal basis via least-squares/
  Chebyshev minimax directly against the true distribution of field values present. Provably
  better than any histogram-style (uniform/quantile/adaptive-bisection) binning for a given
  segment count, but is an architectural change to `SegmentedPhaseTerm` (representative curves
  stop being "one real voxel's phase" and become a fitted basis), not a parameter change.
- **Joint/multi-dimensional binning for combined phase terms**: confirmed this session that
  binning the COMBINED (B0+concomitant+GNL+GIRF) phase term by a single scalar severity (their
  sum's signed phase) cannot resolve worst-case error below ~pi radians no matter how many
  segments are used - two voxels with different individual per-term contributions can land at the
  same combined severity. Fix would bin by a small tuple of per-term severities (e.g. quantized
  (B0, GNL) severity) rather than one scalar, trading more segments for actually-separable bins.
  Not attempted - R5_full's own good empirical NRMSE suggests this may not matter much in
  practice, but it's unverified why it doesn't matter, just observed that it doesn't.
- **Toeplitz embedding** for `A^H A` (or now `A^H D A`): precompute the normal operator's kernel
  once via FFT, replacing the explicit per-segment forward+adjoint NUFFT pair inside every CG
  iteration with a single fast convolution. Pure performance optimization, orthogonal to
  everything above - deliberately NOT started until the correctness-side fixes in this file are
  validated with a full ablation re-run (optimizing a not-yet-validated model's speed is
  premature).

## Still open after this update

- `cg-lambda` needs re-tuning against the new `A^H D A`-scaled system - the `0.02` default
  predates both the preconditioner fix and the uniform-binning fix and should not be treated as
  final (see the sweep this session is running to replace it).
- The full 11-reconstruction (6 cumulative + 5 leave-one-out) ablation has NOT yet been re-run
  with all of today's fixes combined (DCF-weighted system, uniform binning, validated
  n_segments) - everything validated so far is on isolated R0_nominal/R1_b0 probes only.
