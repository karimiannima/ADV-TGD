# C32: Can eight flow samples tell us which direct repairs to check?

This is an exploratory decision experiment on previously examined DTD (C17,
1,752 photos, 47 categories) and Oxford-IIIT Pet (C19, 3,623 photos, 37
breeds). Neither is a new confirmation set. Freeze before extracting any
ranks or retention outcomes. No fitting, inference, tuning, GPU, new data,
identity tasks, external release of private data or selection by outcome.
Local ceiling: 1 CPU hour and 500 MiB additional persistent storage for C32.

Question for a restoration pipeline with finite review capacity: if a batch
can flag one fifth of repairs, does ordering by dispersion of the native
flow draws leave less RGB error in *the same direct predictor's* auto-
accepted patches than inexpensive alternatives? The competing explanation
is that dispersion mainly measures local image variation, already visible
without generating samples. This is a ranking exercise; no coverage
guarantee, risk threshold, human utility or savings from human repair.

## Fixed rules

Use every eligible saved photo with both masks and all fits (11,29,47).
Rank photos **separately** for each dataset, mask and fit; never inspect a
photo's other mask or its hidden pixels to rank. One photo, one vote within
each batch (not equal-category means as in the energy study). Keep the
floor of 0.80 times batch size with smallest warning score. Ties broken by
original roster row. Error = RMS RGB8 distance of the direct point to the
true 48x48 patch, in byte levels, first per photo then averaged over retained
photos and equally over six batches. All methods deliver the identical
direct image. No clipping of errors. Positive gain = control risk minus flow
risk. No tuning or blending of rules.

Rank by integer sums (positive constants and square roots omitted):

* Flow: total sum of squared pairwise distances between eight saved native
  flow draws. Same as total sample variance up to a positive constant.
* Empirical: same on eight saved direct plus training-error draws.
* Ring: channelwise sum of squared deviations about each channel mean of
  the four-pixel-wide exterior frame (56x56 minus 48x48, corners included).
* Seam: squared discrepancy between the direct patch and adjacent visible
  pixels across the four edges (4x48 comparisons).
* Direct contrast: channelwise spatial variance of the predicted patch.
* Refit disagreement: sum of squared pairwise distances between all three
  fitted direct points for this mask (strong control requiring three heads).

## Inference and decision

Stratified paired bootstrap of photo rows with replacement at original
category sizes. For each replicate recompute retained sets with multiplicity;
reuse the same sample across methods, fits and masks. PCG64 seeds 3217 DTD,
3219 Pet. Generate 10,000 samples by sorted category, each via integers(0,n,
size=(10000,n)) on roster-ordered members. Linear percentile intervals
[0.25%,99.75%] for ten primary differences (five comparisons x two cohorts;
nominal Bonferroni 95% family). Conditional on these rosters' mix, fits,
draws and masks, not an estimate of new-training-run variability. Quantile
boundaries and extreme tails can be unstable.

Pursue flow as a practical ranking method only if all ten lower bounds
exceed 1.0 RGB8 RMS level (an exploratory engineering screen, not a validated
perceptual or business threshold). If an upper bound falls below 1, drop a
uniformly material advantage; if below zero, note the specific reversal.
Otherwise unresolved. No rescue by secondary metrics. Report all risks;
full-batch mean is expected random retention, true-error sorting a non-
deployable oracle. Descriptive checks: 60% and 90%, per fit and mask, plus
80% retention separately within category (floor per category, photo
weighted). Report variation, not a new superiority decision.

Check parent receipts, roster and crop arrays, every shard and truth tile.
Sanity-test synthetic ordering, concealed-pixel invariance, multiplicities
and ties before scoring. Have an independent worker reconstruct numbers
from the source files. Do not treat this run as confirmation or a substitute
for the separate calibrated-interval study.
