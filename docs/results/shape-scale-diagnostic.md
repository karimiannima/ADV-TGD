# A small advantage at matched spread before RGB rendering

At the **same trained direct prediction and the same scalar spread**, the flow draw pattern scored slightly better before clipping on both previously examined cohorts. This is not a consistent advantage in how close the delivered RGB pixels are to the missing patch. On DTD at the flow spread, rendering actually reversed the distance comparison; flow retained a score advantage because it kept more diversity.

| Previously examined cohort | Shape contribution before clipping [adjusted interval] | Spread contribution | Sum: native empirical minus flow at direct center | Shape contribution after RGB8 rendering |
|---|---:|---:|---:|---:|
| Oxford Flowers, 128 photos / 8 species | +0.000816 [+0.000662, +0.000970] | -0.000147 | +0.000669 | +0.000764 |
| DTD, 1,752 photos / 47 categories | +0.000762 [+0.000724, +0.000801] | +0.000383 | +0.001146 | +0.000739 |

Positive favors flow. The shape contribution was positive at each saved fit on both cohorts. The different signs in the spread column are dataset averages; the descriptive Flowers interval for the spread term includes zero. The table concerns **re-centered draw sets**, not the score difference between the original unmodified systems.

In RGB8 units, the primary effects are about 0.21 levels on Flowers and 0.19 on DTD (score times 255, not mean pixel error). Both interval upper limits are below +0.002, a study-design reference chosen earlier for these restoration comparisons, not a perceptual threshold. It is documented in the [earlier prospective protocol](https://github.com/karimiannima/ADV-TGD/blob/08c0637dfb3898e14a5c87848b66e8627a92997b/docs/results/conditional-flow-pet-protocol.md), outside the five-file supplement.

## What the comparison holds fixed

For each photo, mask, fit and source ensemble, subtract the pixelwise mean from its eight rendered RGB8 draws. Measure its *spread* as the sum of the 28 distinct-pair normalized RMS distances divided by 64, exactly the diversity credit in the eight-member score. Scale each set of deviations to each of the two original spread values, keeping its spatial and channel structure. Add the same saved direct RGB8 point to all four cells. No truth is used to build the four ensembles.

Before clipping, matched cells have the same center and diversity credit; any difference in score then comes from their mean distance to the actual missing patch. Average the two matched-spread contrasts to get the shape column, and average the two matched-shape contrasts to get the spread column. These sum to the native contrast. Clipping and rounding can change both center and credit; the final column scores the delivered bytes, not an exact match after rendering.

This scores the eight returned members as a discrete forecast: the pairwise-credit denominator is 64, not 56 as in the off-diagonal estimator for independent draws. Changing that denominator would leave the pre-clipping matched-spread shape contrasts unchanged but can change the spread contribution.

| Rendered RGB8 contrast | Difference in mean distance (empirical minus flow) | Credit contribution (flow minus empirical) | Score advantage |
|---|---:|---:|---:|
| Flowers, average of both spreads | +0.000651 | +0.000113 | +0.000764 |
| DTD, average of both spreads | +0.000257 | +0.000482 | +0.000739 |
| DTD, at flow spread only | -0.000346 | +0.001076 | +0.000730 |

Before clipping, the cells place 4.1-5.2% of channel values outside the legal range on Flowers and 3.1-4.1% on DTD. At both spread targets on both datasets, the empirical pattern exceeds the range more often. The primary comparison includes this boundary effect; it does not isolate spatial dependence or compare against a boundary-aware residual bank. No source spread was zero. If one were zero and the other positive, at least one of the four required cells would be undefined and the whole comparison would stop.

Both masks and three fits are averaged within photo, then photos within category and categories equally. The primary shape intervals use 10,000 paired whole-photo resamples within fixed categories and the 1.25th/98.75th percentiles (two-cohort Bonferroni adjustment). They condition on these categories, fits and draws. Other summaries are descriptive. Neither cohort is a fresh confirmation: both informed the earlier center/draw study. There was no new training, inference or Pet scoring.

Across the three fixed fits, pre-clipping shape ranges from +0.000740 to +0.000876 on Flowers and from +0.000644 to +0.000846 on DTD. The spread term changes sign across fits in **both** cohorts. Not every category favors flow: for example, DTD's banded textures favor the empirical pattern at both spreads. We do not infer a population interval for training runs from three fixed fits.

## What this does not identify

“Shape” means everything about the returned deviations that remains after matching **one scalar**. It does not distinguish spatially varying amplitude, channel allocation, correlations, or a pattern that is useful simply because it is generic. A win under this score does not establish calibrated uncertainty, perceptual quality, or a general advantage across training runs. It does not undo the fit-47 reversal against the original empirical ensemble on Pet. [Prospective Pet result](conditional-flow-pet-hybrid.md).

## Reproduction

A second implementation used direct RGB differences to rescore all 11,280 photo/mask/fit cases. All 45,120 out-of-range counts matched exactly; the largest score or diversity-credit discrepancy was below 1.2e-15 and the largest interval-endpoint discrepancy was below 5.5e-17. Both checks used the same saved draws, so this verifies arithmetic, not generalization. SHA256 of the independent comparison receipt: `0aa61b8cf2489a2c9d09ac69b4f171624c67ba3237ade9dbf6bee12fd53da07a`.

Run `python3 check_shape_scale.py` from the directory containing these files to rebuild the point estimates and rendered distance/credit split (standard library). Run `python3 shape_scale.py` and `python3 check_shape_scale.py --rgb-fixture` for the NumPy analytical fixtures. The public scorer exposes `score(flow, empirical, direct, truth)` for an authorized batch of saved RGB8 patches. [Frozen analytical choices](shape-scale-protocol.md) are byte-identical to the local `PROTOCOL.md` named in the [aggregate summary and digests](shape-scale-summary.json). The public aggregates do not regenerate predictions or independently reproduce the photo bootstrap. The receipt hash above identifies a local audit, not a file in this supplement; the Pet result linked above is a separate prior comparison in the parent PR.
