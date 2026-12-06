# What helped in the restoration redesign?

**The strongest result was about where to use flow.** In the tested image
restorers, a directly trained prediction was a better center for a set of
plausible fills than the original flow ensemble's center. Around the same
center, flow-generated variations scored better than resampled training
errors. The practical gain depended on which baseline the hybrid replaced.

| Question | Paired evidence | Interpretation |
| --- | --- | --- |
| Does a full flow ensemble beat a direct prediction plus sampled training errors? | The simpler ensemble had the lower (better) finite energy score on [128 flower photos](conditional-flow-transfer.md) and again on [1,752 texture photos](conditional-flow-dtd-replication.md). [Swapping centers and draws](conditional-flow-center-draw.md) on the saved outputs separated the two effects. | The direct center explained the simpler ensemble's lead. The swap suggested testing direct prediction plus flow draws on new data. |
| Does that hybrid transfer? | With the models and comparison [fixed before evaluation](conditional-flow-pet-protocol.md), the hybrid gained **0.003178** over full flow and **0.000939** over direct plus sampled errors on [3,623 pet photos across 37 breeds](conditional-flow-pet-hybrid.md). Positive gains mean a lower energy score. | Only the gain over full flow cleared the prespecified **0.002** practical margin. This is not evidence of a perceptibly better image or a large gain over the simpler baseline. |
| Does matching visual features to the right training photo help? | On [144 held-out object photos](paired-visual-conditioning.md), the correctly paired adapter gained **0.245 dB** over unchanged LaMa but just **0.043 dB** over shuffled training (95% interval: -0.013 to +0.100). A [separate spatial-layout control](spatial-conditioning-controls.md) also found no clear advantage over scrambling (-0.006 dB). | Training an adapter improved masked pixel fidelity over the original restorer; these controls do not establish that correct visual pairing caused the gain. This was not a language-conditioned diffusion test. |
| What did adding the Drifting loss change? | On [200 source files from the face-image redesign](one-step-source-fidelity.md), source PSNR improved **0.472 dB** overall and **0.566 dB** outside the face mask, but fell **0.061 dB** inside. On [96 object photos in a separate missing-patch task](object-restoration-transfer.md), Drifting reduced masked PSNR by **0.202 dB** versus the same model with plain L1. | Better whole-image fidelity in the first study did not mean better facial detail or better recovery of missing pixels in the second. These are different models and tasks, not pooled data. |

**Suggested use in the paper:** Lead with the prospective hybrid comparison;
use the visual-conditioning and loss controls to qualify the architecture
claims. The face-image audit remeasures source fidelity, not identity or
verification. The object-restoration studies do not establish a gain over
the original biometric pipeline, and none of these reports reconstructs
Table 1.

**Rechecking the evidence:** The [Pet report](conditional-flow-pet-hybrid.md#reproduce-the-aggregate-comparison)
explains how to rebuild the headline gains from public breed summaries.
The [matched-spread diagnostic](shape-scale-diagnostic.md) and its
[bootstrap instructions](shape-bootstrap-reproduction.md) distinguish
checks anyone can run from checks that require the original case scores.
