# What helped in the restoration redesign?

**A better score for eight possible fills did not make flow the best way
to flag a bad repair.** For three fixed fits the hybrid improved average
ensemble scores on new photos. In a separate, retrospective ranking
exercise, even a visible-only edge score outside the hole was a better warning
signal than either flow rule we tested.

| Question | Paired evidence | Interpretation |
| --- | --- | --- |
| What should be the center of the ensemble? | The direct prediction plus sampled training errors beat full flow on [128 flower photos](conditional-flow-transfer.md) and [1,752 texture photos](conditional-flow-dtd-replication.md). [Swapping centers and variations](conditional-flow-center-draw.md) showed that the direct center accounted for the lead. | This suggested a hybrid: keep the direct prediction and add the centered flow variations. |
| Does that hybrid transfer to new photos with the same three fits? | In the [prospective Pet test](conditional-flow-pet-hybrid.md) the hybrid gained **0.003178** over full flow and **0.000939** over direct plus sampled errors, averaged over 37 breeds. It **lost to the simpler ensemble on fit 47**. | Only the average over full flow cleared the **0.002 engineering reference**. The photo intervals hold training fits fixed. This is not a new-fit result or a human preference test. |
| Is it just the amount of variation? | At a common direct center, the [Pet control](repair-ranking/README.md#does-flow-still-help-when-the-spread-is-matched) found a **0.000848** energy-score gain with spread matched before rendering. [Matching returned diversity in expectation](repair-ranking/sensitivity.md) left **0.000831**. | Both gains are small. The first decomposition's spread term on fit 47 (-0.001766) outweighed its pattern term. Neither control is independent of flow. |
| Which repairs should be checked? | At 80% retention the [boundary check](repair-ranking/README.md) reduced retained RMS error versus flow variation by **3.89 RGB8 levels on DTD and 2.40 on Pet**. | Both rules rank the same saved direct outputs. A visible-only edge rule was similarly competitive. Exploratory, not a fresh test. |
| Does matching visual features to the right training photo help? | On [144 held-out object photos](paired-visual-conditioning.md), the correctly paired adapter gained **0.245 dB** over unchanged LaMa but just **0.043 dB** over shuffled training (95% interval: -0.013 to +0.100). A [separate spatial-layout control](spatial-conditioning-controls.md) also found no clear advantage over scrambling (-0.006 dB). | Training an adapter improved masked pixel fidelity over the original restorer; these controls do not establish that correct visual pairing caused the gain. This was not a language-conditioned diffusion test. |
| What did adding the Drifting loss change? | On [200 source files from the face-image redesign](one-step-source-fidelity.md), source PSNR improved **0.472 dB** overall and **0.566 dB** outside the face mask, but fell **0.061 dB** inside. On [96 object photos in a separate missing-patch task](object-restoration-transfer.md), Drifting reduced masked PSNR by **0.202 dB** versus the same model with plain L1. | Better whole-image fidelity in the first study did not mean better facial detail or better recovery of missing pixels in the second. These are different models and tasks, not pooled data. |

**Scope for the paper:** The ensemble result is an analysis of components,
not a recommendation to sample for every task. On Pet the [direct prediction
had lower single-patch RMS](conditional-flow-pet-hybrid.md#what-does-the-score-buy)
than a random hybrid draw (0.1099 vs 0.1361, normalized). The raw range of
hybrid draws covered mean patch brightness less often than the empirical
range (66.58% vs 76.33%). Neither is calibrated coverage. The face-image
audit measures source fidelity, not identity or verification. No result
here establishes a gain over the original biometric pipeline or reconstructs
Table 1.

**Rechecking the evidence:** See the [ranking and spread checks](repair-ranking/REPRODUCE.md).
The [Pet report](conditional-flow-pet-hybrid.md#reproduce-the-aggregate-comparison)
explains how to rebuild the headline gains from public breed summaries.
The [matched-spread diagnostic](shape-scale-diagnostic.md) and its
[bootstrap instructions](shape-bootstrap-reproduction.md) distinguish
checks anyone can run from checks that require the original case scores.
