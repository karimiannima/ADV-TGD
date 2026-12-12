# Matching diversity on returned Pet ensembles

Exploratory control after inspecting the C33 credits, not a new replication
or a tuning pass. The C33 EF control matches FF spread before rendering.
Its returned diversity credit is lower. Is that difference sufficient to
explain the score gain? Use all original C19 Pet cases, masks, fits, breed
weighting, RGB8 rounding and [energy score](../shape-scale-protocol.md)
as in [C33](../pet-spread-protocol.md). No training, model calls, target
information in matching or model selection. Do not alter C33.

For each of the 3,623 x 2 x 3 cases, take FF (the original hybrid):
direct point plus flow deviations from the eight-draw flow mean, clipped
to [0,255], rounded to nearest even. Compute its actual diversity credit,
sum of the 28 unordered pairwise RGB RMS distances divided by 64*255.
Check its energy score against C19 within 1e-11. Form possible controls
by placing centered empirical deviations at the same direct point,
multiplying deviations by a nonnegative scale j/256 and applying the same
clipping and rounding. Use only returned credit, never truth, to set scales.

Find a bracket between j=0 and j=8192, failing the entire analysis if the
upper credit is smaller than the target by more than 1e-13. For 13 steps
bisect at integer midpoint, retaining the lower side as the new low index
when its midpoint credit is strictly below target minus 1e-13, otherwise
retain the midpoint as high. This only preserves a sign bracket, not a
claim of monotonicity or a unique scale. At the adjacent indices choose a
probability for returning the HIGH **whole ensemble** of
(target-low_credit)/(high_credit-low_credit), clipped to [0,1], choosing
high directly if within 1e-13. Compare the exact expected score under
this lottery, not the energy score of 16 pooled draws. Require the
expected credit to match within 1e-11 on every case. Report the nearest
endpoint (ties low) as a deterministic sensitivity and the maximum
absolute credit discrepancy under each rule. Matching holds in expectation
for each case, not for each realized set. The returned centers may shift
after clipping. This is an explanatory comparison requiring flow.

Primary difference: randomized empirical score minus FF (positive favors
FF). Average both masks and all fits per photo, photos within breed,
then 37 breeds equally. Report by fit, plus both component means and the
nearest sensitivity. Use 10,000 paired whole-photo bootstrap resamples
within sorted breeds, one PCG64(3819) stream with integers(0,k,(10000,k))
per breed in roster order. Report linear 2.5 and 97.5 percentiles for the
primary contrast only. A lower bound above zero supports a residual
advantage, an upper bound below zero favors the control, otherwise
unresolved. Keep the 0.002 engineering reference. If the upper bound is
below 0.000424 (about half the observed C33 contrast) call the earlier
gain substantially attenuated; if the lower bound exceeds it call at
least half retained under this intervention. This is a descriptive
reference to a previously observed estimate, not a test of their ratio.

Local CPU only, 45 minutes per implementation and 100 MiB new persistent
storage each. Run fixtures first; independent raw verification before use.
No fallback scale search, alternate objective, exclusion or retuning.
