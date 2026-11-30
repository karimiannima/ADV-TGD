# Prospective hybrid test: Oxford-IIIT Pet

**The hybrid beat both original ensembles on 3,623 held-out Oxford-IIIT Pet photos.** The protocol was [published before Pet inference](https://github.com/karimiannima/ADV-TGD/blob/43983a592dd56e388bcf15dbd9299ebf9b5549fd/docs/results/conditional-flow-pet-protocol.md). The result tests the single hybrid identified on the previously examined [flower and texture cohorts](conditional-flow-center-draw.md). It is not another swap or a search among alternative hybrids.

| Method | Mean finite energy score (lower is better) | Original minus hybrid [adjusted interval] |
|---|---:|---:|
| Original flow | 0.090638 | +0.003178 [+0.003103, +0.003253] |
| Original direct + empirical | 0.088399 | +0.000939 [+0.000859, +0.001017] |
| Direct prediction + flow deviations (hybrid) | **0.087460** | reference |

Positive differences favor the hybrid. At least one upper bound fell below +0.002; a gain of that size against both was not supported. The +0.002 engineering margin is separate from the primary direction test and is not a measure of human preference.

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

## Statistical and integrity checks

The endpoint is the finite energy score of the eight returned RGB8 draws, with normalized patch RMS distance and ordered pairs including self-pairs. We averaged masks and matched fits within photos, photos within breeds, then weighted the 37 breeds equally. Both gains were bootstrapped using the same 20,000 within-breed whole-photo samples. The intervals use the 1.25th and 98.75th percentiles, a Bonferroni adjustment for the two comparisons (nominal 95% familywise coverage). They condition on these breeds, fits and draws.

An independent implementation reconstructed every archived hybrid byte from its direct and flow inputs, rescored all three arms, and reproduced the paired estimates, both intervals and the frozen decision. Cold replay on the first retained photo of each of 37 breeds regenerated 5,550 prediction patches; maximum RGB8 differences for direct, flow, direct+empirical and hybrid were 1, 1, 1, 1.

[Aggregate results, breed/seed/layout breakdowns and receipt hashes](conditional-flow-pet-hybrid.json). Source photos, individual predictions and model weights are not published. This is a masked-patch score comparison, not a human preference, identification, or general-purpose image-quality result.
