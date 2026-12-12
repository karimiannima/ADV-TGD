# Boundary falsification: what does the ranking detect?

The C32 exploratory comparison favored seam over flow on both datasets.
Two explanations compete: immediate edge and color offsets make seam
look good on the full patch, or seam is a proxy for damage deeper inside.
A third explanation is that visible texture alone suffices. This is a
post-hoc falsification on the same exposed photos, not confirmation.
No model calls, training, new photos or output changes. Local CPU <=1 h,
new disk <=250 MiB. No new provider access or data release.

Freeze C32 (selective-risk-protocol.md) cohorts, input checks, ordering,
ties, six batches, 80% screen, photo weighting and mask/fit averaging.
Keep the native flow dispersion and seam ranks exactly; verify full-patch
risks against C32 within 1e-10. Add a visible-only edge score: for the
same 192 seam comparisons, compare the first two exterior pixels along
each outward normal, omitting corners outside the patch. No predicted
pixel enters this negative control. Large score flags for review.

Primary loss: take the central 32x32 of the 48x48 patch (discard eight
pixels on each side). Subtract each patch's own per-channel mean over
that core separately from prediction and truth. Score RGB8-level RMS
between these centered arrays with no rounding or clipping. The hidden
mean is used in scoring only. This removes constant color shifts, not all
low frequencies. Descriptively show uncentered full and core losses too.
Also report the original C32 full-patch loss for the visible-only baseline.

Four primary differences: flow minus seam, and visible-only edge minus
seam, per cohort. Positive favors seam. Same paired, reranked 10,000
stratified photo bootstraps as C32, PCG64 seeds 3417 and 3419, linear
percentiles 0.625 and 99.375 (Bonferroni family of four). Positive lower
limits vs flow in both cohorts weaken the purely edge/constant-bias
explanation. Retain a material advantage only for lower limits above 1.0
in both. Positive lower limits vs the exterior-only control in both
cohorts would support incremental value over that particular texture
rule, not all possible texture predictors. Report negative or mixed
effects without tuning. Check descriptive uncentered losses and per-fit
signs. Reconstruct primary results independently from saved artifacts.
