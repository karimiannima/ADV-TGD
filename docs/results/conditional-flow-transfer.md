# Can a conditional flow improve an already strong image restorer?

On a transfer test from Caltech-101 to Oxford Flowers-102, an eight-draw rectified flow beat unchanged LaMa returning one image, but not two inexpensive sampling controls. The best mean energy score was 0.06973 for a direct predictor with empirical training residuals, versus 0.07222 for the learned flow. Lower is better. The flow failed the prespecified joint usefulness test, including its point-fidelity safeguard.

![Masked energy score for three returned ensembles and three point predictions on the same Oxford photos.](conditional-flow-scores.png)

## What changed

Both new heads received the same frozen big-LaMa output, masked image context and local visual-only CLIP ViT-B/32 descriptors. A direct convolutional head learned the missing low-resolution RGB residual by squared error. An equally sized rectified-flow head learned the velocity from Gaussian noise to that residual. Both used 45,923 trainable parameters, the same paired initializations and minibatches, 512 updates of 16 files, and three fixed seed pairs. The flow generated eight 12 x 12 residuals per view by eight Euler steps before upsampling onto LaMa's 48 x 48 output patch. This targets coarse corrections, not full-resolution image synthesis.

The two empirical controls sampled eight residuals from distinct training photos with the same mask layout, centered them, and added them either to LaMa or to the direct prediction. All three ensembles chose a single spread scale on 48 Caltech development files, from the same grid of 0, 0.5, 1 and 1.5. The flow selected the grid maximum, 1.5; both empirical controls selected 1. The test did not choose scales or checkpoints. No inference about an untested larger scale follows.

The 512 Caltech training photos and 48 development photos were existing training/development rosters, not fresh evidence. The external cohort consisted of 16 photos in each of eight deterministically chosen categories in the [official Oxford Flowers-102 test split](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/). Two masks in each native 160 x 160 crop were treated as repeated measurements. No Oxford photo entered fitting or calibration. No exact or screened perceptual duplicates crossed splits; two near-matches within the inherited training/development partitions were retained. Different datasets do not guarantee disjoint plant specimens, taxa, or pretraining.

## Primary comparisons

| Comparison | Paired difference [95% interval] | Gate |
|---|---:|---|
| Gain vs direct + empirical residuals | -0.00249 [-0.00289, -0.00209] | Lower bound >0.002 |
| Gain vs native + empirical residuals | -0.00026 [-0.00075, +0.00024] | Lower bound >0.002 |
| Gain vs native point | +0.01704 [+0.01532, +0.01875] | Lower bound >0.002 |
| Flow-mean MAE minus native-point MAE (RGB8) | +1.014 [+0.849, +1.180] | Upper bound <0.5 |

Positive energy-score gains favor flow; a positive MAE cost is worse. The joint decision required all four gates. The score is the average patch RMS distance of each returned draw to the observed truth minus half the average RMS distance among all ordered draw pairs, including self-pairs, on RGB scaled to [0,1]. A point predictor is scored by RMS alone. This evaluates the finite ensemble actually returned, not an infinite generator or the best of eight draws. We averaged views and fits within each photo and resampled whole photos 10,000 times within the eight fixed categories. Intervals do not measure new-seed or new-species uncertainty.

## What accounts for the difference?

**Prespecified dispersion diagnostic.** Keep each recipient's flow ensemble mean, but replace its centered draws with another photo's centered draws within the same test species, layout and seed. Correct assignment improved the score by +0.000552 [+0.000349, +0.000756] before clipping; after clipping to legal RGB the gain was +0.000552 [+0.000349, +0.000761]. This suggests some image-specific variation. It is a nondeployable diagnostic on the same photos, not evidence that the model recovers the true conditional distribution.

**Post-hoc baseline decomposition.** Relative to a single native LaMa fill, the direct-plus-empirical ensemble improved energy score by +0.01953 [+0.01777, +0.02130], with improvement on 120/128 photo averages. Comparing the direct point to the native point accounts for +0.00291; converting the direct point to a residual ensemble adds +0.01662. Adding empirical residuals even to unchanged LaMa improved the score by +0.01730. These comparisons explain the observed ordering; they use the same test cohort and are not a separate confirmation.

**Perceptual check on single images (prespecified secondary).** Before scoring LPIPS, compute the pixelwise mean of the eight returned flow images and round it to RGB8. Native LaMa had lower LPIPS than the flow mean both on full images and on just the holes. Direct vs flow-mean results depend on the crop. LPIPS is not human preference and does not evaluate sample diversity.

| Point output | Whole-photo LPIPS | Patch-only LPIPS |
|---|---:|---:|
| Native LaMa | 0.025863 | 0.087916 |
| Direct | 0.026903 | 0.097192 |
| Rounded flow mean | 0.027399 | 0.092729 |

## Runtime and checks

| Eight RGB8 image outputs per masked photo | Local p50, ms | Local p95, ms |
|---|---:|---:|
| Flow ensemble | 106.9 | 118.1 |
| Direct + empirical residuals | 103.5 | 113.3 |
| LaMa + empirical residuals | 89.9 | 98.3 |

These are interleaved single-photo CPU/Apple GPU timings on 24 development cases after six warmups per method. They include masking, the necessary backbone(s), head or donor sampling, device transfers and assembling all eight composites, but not loading a model or photo from disk. The native empirical control needs no CLIP or trained correction head. Only the flow used eight velocity evaluations per draw; draws can be batched. This is not a speed claim for other hardware.

All six trained states and saved stage hashes were checked. A clean reload regenerated 1,200 prespecified patches with maximum difference 0/255. An independent integer-Gram scorer reproduced the primary decision; the shareable [NumPy reference scorer](finite_ensemble_energy.py) also reproduced all three mean distribution scores across 2,304 ensemble cases. The perceptual check compared two implementations on 3,584 image/patch values. [Machine-readable aggregate results](conditional-flow-summary.json) include the species-level estimates, calibration curves and paired intervals.

**Scope:** this is a conditional flow-matching implementation and a practical negative result for this trained architecture on this transfer test. It neither evaluates the original biometric method nor establishes that stronger learned flows cannot help. Natural photos supply one observed missing patch, not a known probability distribution. Do not interpret an energy-score improvement as a guarantee of visual quality.
