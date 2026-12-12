# Prospective hybrid test: Oxford-IIIT Pet

**Averaged over three saved fits, the hybrid scored better than both original eight-member ensembles on 3,623 held-out Oxford-IIIT Pet photos. It lost to the empirical ensemble on one of the three fits.** The protocol was [published before Pet inference](https://github.com/karimiannima/ADV-TGD/blob/43983a592dd56e388bcf15dbd9299ebf9b5549fd/docs/results/conditional-flow-pet-protocol.md). The new photos test the single hybrid identified on the previously examined [flower and texture cohorts](conditional-flow-center-draw.md), using the same saved fits. This tests transfer to new photos, not to new training runs.

| Method | Mean finite energy score (lower is better) | Original minus hybrid [adjusted interval] |
|---|---:|---:|
| Original flow | 0.090638 | +0.003178 [+0.003103, +0.003253] |
| Original direct + empirical | 0.088399 | +0.000939 [+0.000859, +0.001017] |
| Direct prediction + flow deviations (hybrid) | **0.087460** | reference |

Positive differences favor the hybrid. Only the gain over flow cleared the prespecified +0.002 engineering margin; even the upper bound against direct + empirical was below it. The margin is separate from the primary direction test and is not a measure of human preference.

![Prospective paired gains on Pet](conditional-flow-pet-hybrid.png)

## Cohort and paired design

We used the official test list of the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., CVPR 2012). All eligible survivors were kept; no image or breed was chosen using an outcome. The design used two 48 x 48 masks per 160 x 160 native center crop. Raw file, crop and reflection-aware perceptual hashes were screened against the fixed previous study material, eligible Pet train/validation material, and other test candidates. A perceptual match need not be a true duplicate; the screen does not establish subject-disjoint or pretraining-disjoint evaluation.

Inclusion counts are listed below; overlap reasons are screening criteria, not claims of identical pets.

| Cohort screen | Count |
|---|---:|
| Official Pet test photos | 3,669 |
| Undersized or undecodable | 7 |
| Matched previously used Caltech / flower photos | 0 |
| Matched previously tested DTD photos | 7 |
| Matched Pet train/validation photos | 25 |
| Matched an earlier retained Pet test photo | 7 |
| Retained for scoring | 3,623 |

We reused the three paired direct/flow fits, the frozen backbones, training residual bank and original development spread choices. All three arms see identical input photos and masks. For the hybrid, the literal RGB8 direct point replaces the calibrated eight-draw flow's pixelwise mean; the eight deviations themselves are unchanged before clipping and ties-to-even rounding. No Pet image was used for fitting or tuning. The hybrid uses both heads; this study does not establish a compute saving.

## Does the average describe every photo?

| Comparator | Hybrid wins / ties / losses (photos) | Breeds with positive mean gain |
|---|---:|---:|
| Flow | 3,477 / 0 / 146 | 37 / 37 |
| Direct + empirical | 2,480 / 0 / 1,143 | 36 / 37 |

The hybrid beat both on the same 2,381 of 3,623 photos after averaging masks and fits within each photo. 3.18% of hybrid draw channel values lay outside the RGB8 range before clipping (equal breed weights). Sampling uncertainty need not be uniform across breeds.

## Does it hold for each trained fit?

| Saved fit | Flow ES | Direct + empirical ES | Hybrid ES | Flow minus hybrid | Empirical minus hybrid |
|---|---:|---:|---:|---:|---:|
| 11 | 0.089305 | 0.088325 | 0.086735 | +0.002569 | +0.001589 |
| 29 | 0.090545 | 0.088602 | 0.086360 | +0.004185 | +0.002242 |
| 47 | 0.092064 | 0.088271 | 0.089284 | +0.002780 | **-0.001013** |

The empirical ensemble beat the hybrid on fit 47. Its empirical-minus-hybrid interval was [-0.001148, -0.000882] when resampling photos with this fit fixed (descriptive 95%, not adjusted across the fit-level comparisons). Dropping any one breed left both three-fit average gains positive; that check does not remove the fit reversal.

On the two previously examined discovery cohorts, empirical-minus-hybrid gains for fits 11, 29 and 47 were +0.001256, +0.001034 and +0.000508 (Flowers), and +0.001947, +0.001585 and +0.000293 (DTD). Fit 47 had the smallest gain on all three cohorts, but reversed sign only on Pet. These comparisons reuse the same fits and are descriptive, not three independent seed replications.

## What does the score buy?

The original JSON's `headline` and `decision` record the frozen direction
test on the **pooled fixed-fit average**, not unanimity across fits or an
engineering-margin decision. The later [matched-spread follow-up](repair-ranking/README.md#does-flow-still-help-when-the-spread-is-matched)
separates the two components on the same photos. It does not replace the
original comparison.

These are post-hoc checks on the same photos, not new replications. Against direct + empirical, a uniformly chosen hybrid draw reduced mean patch RMS by 0.000948. The diversity term offset that gain by 0.000008. Omitting self-pairs from the spread calculation left the averaged gains positive (+0.003099 over flow, +0.000938 over empirical); no new intervals were calculated for this sensitivity. It is not an unbiasedness claim: the hybrid members share their realized center. The original comparison alone does not separate the shape of the deviations from their development-chosen scale.

For a system returning **one patch**, the deterministic direct prediction had lower RMS than a random hybrid draw (0.109909 versus 0.136071). For uncertainty about **mean patch brightness**, the hybrid's raw eight-draw range was narrower but included the truth less often than the empirical range (66.58% versus 76.33%). These are different comparisons; a lower ensemble energy score establishes neither better single-image fidelity nor better coverage.

## Statistical and integrity checks

The endpoint is the finite energy score of the eight returned RGB8 draws, with normalized patch RMS distance and ordered pairs including self-pairs. We averaged masks and matched fits within photos, photos within breeds, then weighted the 37 breeds equally. Both gains were bootstrapped using the same 20,000 within-breed whole-photo samples. The intervals use the 1.25th and 98.75th percentiles, a Bonferroni adjustment for the two comparisons (nominal 95% familywise coverage). They condition on these breeds, fits and draws.

An independent implementation reconstructed every archived hybrid byte from its direct and flow inputs, rescored all three arms, and reproduced the paired estimates, both intervals and the frozen decision. Cold replay on the first retained photo of each of 37 breeds regenerated 5,550 prediction patches; maximum RGB8 differences for direct, flow, direct+empirical and hybrid were 1, 1, 1, 1.

[Aggregate results, breed/seed/layout breakdowns and receipt hashes](conditional-flow-pet-hybrid.json). Source photos, individual predictions and model weights are not published. This is a masked-patch score comparison, not a human preference, identification, or general-purpose image-quality result.

## Reproduce the aggregate comparison

From the PR checkout, run `python3 docs/results/audit_pet_scores.py` (Python 3.10+). It recomputes the headline means and gains from the 37 published breed rows, checks the three fit contrasts, and reports the leave-one-breed-out range. The [supplement](conditional-flow-pet-audit.json) includes aggregate score terms, checks and fit-specific intervals. These aggregates alone do not reproduce photo resampling or regenerate any images.

With the original authorized case archive and NumPy 1.22+, run `python3 docs/results/audit_pet_scores.py --archive /path/to/case-archive`. It verifies the case and roster hashes and reproduces the primary adjusted intervals and descriptive per-fit intervals from case scores. This is not a raw-image rerun. The protocol's SHA-256 is `21e61c43e5341b68bc3900d7f4f74025e6855bf1efee2be2fe44c04e5e9c22bb`; the recorded raw-archive verification found zero maximum RGB8 discrepancy reconstructing the hybrid from its saved inputs. This differs from cold replay, which permits small numeric differences.
