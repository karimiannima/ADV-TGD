# Reproduce the Cycle 24 photo bootstrap

This is a score-table verifier, not an image scorer. Both the verifier and its
synthetic tests require Python 3.10+ and NumPy 1.22+. The tests generate their
own toy scores; they do not need cohort files, images, or network access.

From the directory containing the two Python files:

```sh
python -B -m unittest -v test_shape_bootstrap
python -B shape_bootstrap.py --cohort Flowers --cases "$FLOWERS_CASES" --roster "$FLOWERS_ROSTER" --summary "$SHAPE_SUMMARY"
python -B shape_bootstrap.py --cohort DTD --cases "$DTD_CASES" --roster "$DTD_ROSTER" --summary "$SHAPE_SUMMARY"
```

Set the variables to files you are already authorized to use. The cases are the
original `CASES_Flowers.npz` or `CASES_DTD.npz`, the roster is the corresponding
parent's original `ROSTER.json`, and the summary is the published
`shape-scale-summary.json`. Files are authenticated by their exact SHA-256
bytes before parsing; do not reserialize them. There is no pin override.
The script emits aggregate JSON on success or exits nonzero on failure.
Import `verify(cohort, cases, roster, summary)` for the same checked operation.
`bootstrap(es, categories, seed=...)` is an in-memory numerical function for
arrays, not an authenticated file loader.

### What authenticates a row

The native ES archive contains scores, credits and outside counts, **not photo
IDs**. Row `i` is assumed to belong to row `i` of the matching roster's
`test` list, in its stored order. The roster pin comes from the parent receipt
and Cycle 24 freeze; the case pin also appears in the published summary.
These hashes authenticate the files, not an ID join. The reported
`matched_cases` is a count check (roster photos x two masks x three fits),
not a count of independently identified photos.

During production, a separate raw-RGB replay checked both saved truth tiles'
SHA-256 digests against the corresponding roster row, then rescored all 11,280
photo/mask/fit cases and compared them with the primary arrays. The
[diagnostic at the recorded PR #7 commit](https://github.com/karimiannima/ADV-TGD/blob/1dc01a47d01d0aaaf55ad2bbe923d190acf1a114/docs/results/shape-scale-diagnostic.md#reproduction)
reports that replay and its receipt digest. This is evidence for the producer's
row order relative to the pinned roster, not independent proof of the roster's
original identities or labels. This verifier does not repeat the raw check.
Agreement with category means cannot detect a within-category row permutation
or a misalignment shared by the scores and the reference summary.

### Cells and effects

Each ES array has axes `(photo, mask=2, fit=3, regime=2, cell=4)`. Fit order is
11/29/47; regimes are `unbounded` (preclip) and `returned_rgb8` (clipped and
rounded). F denotes flow and E denotes empirical. In FF/FE/EF/EE, the first
letter selects the centered eight-draw pattern (shape); the second selects the
target spread at the same direct point. Spread is the sum of the 28 unordered
pairwise RGB RMS distances in byte levels divided by `64*255`. **Scale** is
the effect of changing that scalar target, not a second spread measure.

Lower ES is better. At fixed spread the shape contrasts are EF minus FF and
EE minus FE. Their mean is the shape effect: positive favors the flow pattern.
The scale effect is the mean of FE minus FF and EE minus EF; total is EE minus FF.

### Inference and decision

Average six mask/fit observations within each photo; retain all regimes and
cells together. Within each sorted fixed category, resample whole photos in
original test-roster order with replacement, at the original category size.
Weight categories equally; do not pool cohorts. The [public summary](https://github.com/karimiannima/ADV-TGD/blob/1dc01a47d01d0aaaf55ad2bbe923d190acf1a114/docs/results/shape-scale-summary.json)
reports 16 photos in each of the eight Flowers categories and 22 to 40 per
category across the 47 DTD categories.

The two primary intervals are for **preclip shape**, one per cohort. The
protocol splits the family alpha of 0.05 across these two intervals by
Bonferroni: each is nominally two-sided 97.5%, using linear 1.25th and
98.75th percentiles. The other 18 intervals (of 20 across both cohorts,
two regimes and five effects) are descriptive, not additional decision gates.

Apply the first matching case:

1. **Support** a flow shape advantage beyond scalar spread on these cohorts
   and fits if both primary lower bounds are strictly above zero.
2. **Reject** a consistent advantage if either primary upper bound is strictly
   below zero.
3. **Unresolved** for every other pair of intervals. For example, a positive
   lower bound in one cohort and an interval containing zero in the other
   are unresolved. A bound equal to zero satisfies neither strict inequality.

For case 1, if either upper bound is below the inherited +0.002 engineering
reference, report a small score effect, not a practically large gain across
both cohorts. An upper bound reaching +0.002 does not establish a gain that
large. The reference is not a perceptual threshold.

Only photos are resampled. The categories, two masks, three fits and eight
realized draws are held fixed; the intervals do not include variation from
retraining or drawing new ensembles. The endpoints used for the decision are
conditional on the prescribed PCG64 seeds (241201 Flowers; 241202 DTD) and
10,000 replicates. The Cycle 24 freeze and independent replay both used NumPy
2.5.2. A fixed seed does not eliminate Monte Carlo error or guarantee bitwise
agreement across NumPy versions. Nominal coverage is not guaranteed in finite
samples.

The verifier checks all cell and effect means, interval endpoints, per-fit
effects, category counts and cell means, mean credits, and outside fractions
against the published summary (absolute tolerance `1e-11`, no relative
tolerance). If version drift moves any checked result beyond that tolerance,
verification fails even when all input hashes match. Outside fractions count
out-of-range components among eight draws
of a 48 x 48 RGB patch (`8*48*48*3` components). The verifier does not
revalidate image-derived scores.

**With public files only:** run `python -B check_shape_scale.py` from the
directory containing that checker and `shape-scale-summary.json`. It rebuilds
the real Flowers and DTD category-weighted point estimates from the published
category means, using only the Python standard library. Those means do not
preserve the paired per-photo observations. Reproducing the photo-bootstrap
intervals requires the authorized case archive and matching roster.
