# External replication on texture photographs

**The simpler ensemble again scored better on average.** On 1,752 held-out texture photos, the energy-score difference was **+0.00136** (paired 95% interval **[+0.00118, +0.00153]**). The interval did not reach the prespecified +0.002 gain threshold. Positive values favor the direct prediction plus empirical training residuals. The threshold is an engineering choice, not a perceptual one.

| Held-out cohort | Photos | Fixed categories | Direct + empirical ES | Flow ES | Flow minus direct + empirical [95% interval] |
|---|---:|---:|---:|---:|---:|
| Oxford Flowers-102 | 128 | 8 | 0.06973 | 0.07222 | +0.00249 [+0.00209, +0.00289] |
| Describable Textures Dataset | 1,752 | 47 | 0.08771 | 0.08906 | +0.00136 [+0.00118, +0.00153] |

![Paired estimates and category-level differences](conditional-flow-dtd-comparison.png)

## What changed

For prediction, only the test cohort changed. We took the entire first official test split of [Oxford's Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) (Cimpoi et al., *Describing Textures in the Wild*). Of 1,880 files, 0 failed image eligibility, 10 matched earlier study material, and 118 were removed as within-split matches. We kept all 1,752 survivors across 47 categories. The outcome-blind screen compared original bytes, crop bytes and perceptual hashes of full images and crops, including reflections, against 1,040 previously used photos and eligible DTD photos. A perceptual match is not proof two specimens are identical; absence of a match does not rule out pretraining overlap.

Among the 128 rejected photos, 3 matched their recorded witness by exact file or crop hash. The remainder matched only by the perceptual rule; this can also exclude genuinely different but similarly patterned textures. Counts range from 22 to 40 retained photos per category.

We reopened the three matched pairs of saved direct/flow heads, the original residual bank and the original spread choices (1.0 empirical; 1.5 flow). Both methods received the same masked 160 x 160 native crops and two 48 x 48 masks per photo. The direct ensemble uses eight empirical training residuals; the flow uses eight draws with eight Euler steps. No training, model selection, DTD calibration or Oxford inference was run. The [original Oxford report](conditional-flow-transfer.md) remains unchanged.

## What varies across photos

- The simpler ensemble scored better on **1,225/1,752** photos (0 ties, 527 losses; two masks and three fits averaged first). **41/47** fixed texture categories favored it on average.
- Its gain was +0.00155 on center masks and +0.00116 on offset masks. Across the three matched fits, the mean gain ranged from +0.00010 to +0.00287.
- DTD minus Oxford gain: **-0.00114**, paired within each dataset, independent resampling across datasets, 95% interval **[-0.00157, -0.00069]**. This is a difference between these particular cohorts, not a causal effect of texture content.
- Resampling both categories and their photos as a sensitivity check gave a DTD interval of [+0.00099, +0.00170]. The primary interval fixes the 47 categories. Neither analysis treats the two masks, three model pairs or eight draws as independent photos.

**The center of the ensemble matters.** In a prespecified secondary comparison, centering the same empirical residuals on the unchanged native LaMa fill gave ES 0.08949; the flow scored better (flow minus native+empirical -0.00042, 95% interval [-0.00066, -0.00019]). The primary result concerns residuals added to the **trained direct prediction**, not every residual ensemble.

## Scoring and checks

Lower energy score is better. The [reference implementation](finite_ensemble_energy.py) scores normalized RGB8 RMS against the truth and subtracts half the ordered-pair mean distance among the returned draws, including self-pairs. The primary analysis weighted each category equally and used 10,000 paired, whole-photo bootstrap draws per category. These intervals condition on the saved heads, bank and random draws.

An independent implementation recomputed every score from the saved output patches; largest per-case absolute discrepancy: 2.2e-16. Cold replay from the six checkpoints regenerated 7,050 prediction patches on 47 photos, one per category (largest absolute RGB8 difference: 1; 12 changed channel values). The [aggregate results and receipt hashes](conditional-flow-dtd-summary.json) include all category estimates, secondary comparisons and inclusion counts. No source images, weights or individual predictions are distributed here.

Verification note: the initial independent verifier stopped at the official category `polka-dotted` because its category-name check allowed letters only. A separately hashed verifier revision accepts that exact label and checks every retained filename against Oxford's official split list. No photo, prediction, score formula, threshold, or bootstrap rule changed. The original verifier and the repair record are preserved.

This supports a comparison of these two finite ensembles on this restoration task. It does not establish human preference, calibrated uncertainty, a biometric outcome, or superiority of one model family in general.
