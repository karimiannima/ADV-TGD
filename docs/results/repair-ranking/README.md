# Scoring a set of repairs and deciding which repairs to check

A generator can improve the score of a set of possible fills without being a
good warning system for a single repair. We separated those decisions using
saved predictions. **For ranking repairs, even a rule that looks only at
visible pixels left less error than either tested flow rule.** For scoring
eight possibilities, the hybrid retained a small advantage when we matched
diversity before clipping and, in a [separate check](sensitivity.md), in
expectation after rendering. These controls still use flow, and the latter
does not force the returned means to match.

These are **post-hoc diagnostics** on the previously studied [DTD](../conditional-flow-dtd-replication.md)
and [Oxford-IIIT Pet](../conditional-flow-pet-hybrid.md) photos. They are not
new replications of the prospective Pet test. No retraining, new generation
or selection of successful cases. Three fixed fits (11, 29, 47) and two
mask locations per photo are repeated measurements, not six new photos.

## Which repairs should be flagged?

Every rule ranks **the same direct repairs**. Within each dataset, mask and
fit, set aside the highest warning scores and keep the floor of 80% of
photos (1,401/1,752 DTD; 2,898/3,623 Pet). For each retained photo compute
RGB root-mean-square error on the 48 x 48 missing patch in byte levels,
then average photos and the six batches. Lower is better. The rule sees no
missing ground truth. This is batch ranking, not a calibrated confidence
threshold or a measurement of reviewer effort.

| Warning score | DTD | Pet |
| --- | ---: | ---: |
| Random ranking (expectation) | 27.69 | 28.06 |
| Variation among eight direct + empirical draws | 27.55 | 27.88 |
| Variation among eight flow draws | 26.20 | 26.79 |
| Disagreement across three direct fits | 25.21 | 25.67 |
| Contrast inside direct patch | 24.41 | 25.23 |
| Contrast in four-pixel visible frame | 24.13 | 25.49 |
| Mismatch across the repair boundary | 22.31 | 24.39 |
| Visible edge only (follow-up) | 22.21 | 24.64 |
| Mean distance of flow draws to the direct point (follow-up) | 25.89 | 26.48 |
| Oracle ranking by true error (unavailable at deployment) | 20.47 | 22.68 |

The boundary rule sums squared RGB differences across the 192 pixel pairs
straddling the hole. The visible-only control shifts every pair one pixel
outward. It uses **no generated pixels**. Variation is the sum of squared
distances across pairs of draws. The follow-up flow proxy averages eight
RMS distances to the actual direct prediction, so common offsets matter.

## Attempts to explain away the result

Numbers are **first rule's retained error minus second rule's**. Positive
favors the second. These are differences between policies on a shared batch,
not differences on an identical subset of retained photos.

![Paired reductions in retained error on DTD and Pet. Both edge rules outperform the flow distance rule.](ranking.png)

| Question and comparison | DTD [adjusted interval] | Pet [adjusted interval] |
| --- | ---: | ---: |
| Full patch: flow variation minus boundary | 3.89 [3.26, 4.54] | 2.40 [2.15, 2.64] |
| Centered core: flow variation minus boundary | 4.11 [3.48, 4.77] | 2.39 [2.13, 2.64] |
| Centered core: visible edge minus boundary | 0.00 [-0.29, 0.27] | 0.29 [0.12, 0.45] |
| Full patch: flow distance to direct minus boundary | 3.57 [3.01, 4.18] | 2.09 [1.87, 2.30] |
| Full patch: flow distance to direct minus visible edge | 3.68 [3.13, 4.28] | 1.84 [1.62, 2.07] |

The [texture sensitivity](sensitivity.md#are-edge-scores-just-picking-smooth-images)
adds the missing flow-variation versus visible-edge intervals. The visible
rule also won against both flow rules after normalizing errors by local
contrast. The boundary score did not clearly win every such comparison.

* **Is it just border error or a color cast?** Keep the rankings, remove an
  eight-pixel rim and subtract each central 32 x 32 patch's own channel means
  before scoring. The boundary advantage over flow variation persists.
  But the boundary rule did not clearly improve on the visible-only control
  in both datasets. Local texture is a plausible explanation; this does
  not show the model recognizes its own errors.
* **Was dispersion a weak proxy?** Direct-to-flow distance reduced average
  error by about 0.32 on DTD and 0.31 on Pet versus flow variation (not
  on Pet fit 29). Both edge rules still beat this alternative.
  The result concerns these warning
  scores, not every possible learned combination or all uncertainty methods.
* **Is it just which categories get retained?** With a separate 80% quota
  per category, variation versus boundary risks were 26.50 vs 23.10 on DTD
  and 26.94 vs 24.85 on Pet. The direction also held at 60% and 90% global
  retention and in each fit at 80% (descriptive).

Intervals rerank each of 10,000 paired within-category photo bootstrap
samples, including duplicates at the cutoff. The initial study used 99.5%
intervals for ten contrasts; each follow-up in the table used 98.75% for four. These
are separate Bonferroni families, not a correction for choosing follow-ups
after seeing the first result. The initial file stores control minus flow;
the first row above reverses sign and exchanges endpoints. The one-level
screen is an engineering convention, not a perceptual threshold. Results
condition on the category mix, masks, draws and fits. There is no test here
of absolute risk control, human judgments, uniform benefit across groups,
new training runs, speed, or a biometric endpoint.

## Can flow help with borderline decisions?

In a further diagnostic, keep the lowest 70% by boundary mismatch, flag
the highest 10%, then use direct-to-flow distance to order the middle
20% until 80% are retained overall (counts rounded down). Gains below are
reductions in **overall retained** RMS error when using flow in that band.

| Comparator within the band | DTD [adjusted interval] | Pet [adjusted interval] |
| --- | ---: | ---: |
| Continue with boundary alone | -0.228 [-0.492, -0.023] | -0.080 [-0.176, 0.026] |
| Uniform random selection, expectation | 0.172 [0.003, 0.321] | 0.218 [0.144, 0.289] |

Flow beat random selection on both cohorts, narrowly on DTD. This shows
it ranks difficulty inside this coarse band. **It was
worse than continuing with the boundary score on DTD and inconclusive
against that rule on Pet** (10,000 paired resamples, band rebuilt each
time, 98.75% intervals over four contrasts).
Even perfect ordering inside this band could improve on boundary alone
by at most 1.004 levels on DTD and 0.757 on Pet in the observed batches.
The one-level screen was therefore unattainable on Pet. These results
do not exclude useful information in other combinations of features.

**Is the +0.003 bound sensitive to simulation noise?** In a
[numerical check](tail-precision-protocol.md) of both DTD contrasts,
one of ten new 10,000-resample blocks put that lower limit below zero.
Pooling all 100,000 new resamples gave a random-minus-flow lower limit
of +0.0048 (simulation bracket +0.0019 to +0.0072). The boundary-minus-flow
upper limit was -0.0161 (bracket -0.0198 to -0.0122). These brackets cover
the four bootstrap endpoints simultaneously with at least 99% confidence
over resampling randomness alone. Two original upper endpoints (-0.02285
and +0.32146) were outside the new brackets. The signs were stable but
the precise endpoints were not. This does not add evidence from new photos
or replace the study intervals above.

Below, each column changes only the ordering **inside the band**. Values
are overall retained RMS, averaged across the two masks (lower is better).
The visible-only alternative improved the mean on DTD but not Pet versus
continuing with the boundary rule. Flow edged out boundary on Pet fit 47
only. These fit-level comparisons are descriptive.

| Dataset and fit | Boundary | Flow | Random | Visible edge | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| DTD 11 | 22.309 | 22.520 | 22.674 | 22.061 | 21.272 |
| DTD 29 | 22.273 | 22.485 | 22.680 | 22.028 | 21.275 |
| DTD 47 | 22.361 | 22.623 | 22.788 | 22.161 | 21.383 |
| DTD mean | 22.314 | 22.543 | 22.714 | 22.083 | 21.310 |
| Pet 11 | 24.368 | 24.432 | 24.652 | 24.474 | 23.599 |
| Pet 29 | 24.444 | 24.628 | 24.751 | 24.565 | 23.690 |
| Pet 47 | 24.368 | 24.359 | 24.670 | 24.505 | 23.619 |
| Pet mean | 24.393 | 24.473 | 24.691 | 24.515 | 23.636 |

## Does flow still help when the spread is matched?

On Pet, put both eight-draw patterns around the same direct prediction.
Rescale centered empirical variations to match the native flow diversity
credit **before** clipping. Clip and round both ensembles to RGB8 and
recompute their energy scores, including the actual returned credit.
The empirical control uses the flow's spread, so this is a diagnostic,
not a cheaper replacement. It differs from the original empirical
ensemble in both centering and scale.

| Pet energy-score gain for hybrid | Fit 11 | Fit 29 | Fit 47 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Against original empirical ensemble | 0.001589 | 0.002242 | **-0.001013** | 0.000939 |
| Against spread-matched, recentered empirical | 0.000875 | 0.001000 | 0.000670 | 0.000848 |

The second row's 95% paired interval is **[0.000823, 0.000874]** (10,000
whole-photo resamples within 37 breeds; breeds weighted equally, unlike
the ranking exercise). All three fit-specific differences are positive
in this controlled comparison. The average effect is below the original
0.002 engineering reference. The earlier fit reversal against the **actual**
alternative remains. Removing one fit at a time gives means of
0.000288 to 0.001916 against that original alternative. None of these
intervals measures between-training-run uncertainty.

After clipping, the two spreads differ. In the [returned-credit test](sensitivity.md#a-score-gap-is-not-an-explanation),
matching the diversity credit in expectation left a gain of 0.000831.
The credit difference in the earlier comparison did not by itself explain
the result.

**Why the exception on fit 47?** Apply the [two-factor decomposition](../shape-scale-protocol.md)
after rendering. Compare the two patterns at each target spread and
average the two gains. For the spread term, instead hold the pattern
fixed, change the spread and average over patterns.

| Fit | Pattern term | Spread term | Total: recentered empirical minus hybrid |
| --- | ---: | ---: | ---: |
| 11 | +0.000862 | +0.000813 | +0.001676 |
| 29 | +0.000994 | +0.001442 | +0.002436 |
| 47 | +0.000736 | **-0.001766** | **-0.001030** |

The pattern term favored flow at both spread settings on every fit.
On fit 47 the spread disadvantage outweighed it. This explains the
reversal in the **recentered comparison** up to rounding, not why the
model learned that spread. The original empirical method also has a
different center; its contrast is not exactly the sum in this table.

## Reproduction

See the [protocols, commands and aggregate checks](REPRODUCE.md).
The fixed-rejection setup follows the question in [Zaoui et al.](https://proceedings.neurips.cc/paper/2020/hash/e8219d4c93f6c55c6b10fe6bfe997c6c-Abstract.html);
we compare finite batches with a fixed predictor and RMS loss, not their
estimator. A [learned loss predictor](https://jmlr.org/papers/v24/21-0048.html)
on separate development errors is a stronger follow-up than another
handcrafted score on these exposed photos.
