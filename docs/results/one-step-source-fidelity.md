# Where did Drifting improve source fidelity?

Adding the Drifting training objective to the one-step redesign improved
whole-image fidelity to the source. The improvement was concentrated outside
the face mask. Inside the mask, fidelity decreased slightly in both seeds.
This is a comparison with **the same redesign trained without Drifting**,
not with the original ADV-TGD pipeline.

## Paired results

The post-hoc audit used 200 test source files, two training seeds and the
final checkpoint for each model: 800 saved output images. The mask was the
same for both arms on a given source. Positive PSNR differences (dB) indicate
closer reconstruction of the source.

| Region | Mean per-file difference [95% interval] | Difference after pooling pixel errors [95% interval] | Improved in both seeds |
| --- | ---: | ---: | ---: |
| Whole image | +0.472 [+0.429, +0.514] | +0.465 [+0.422, +0.507] | 157/200 |
| Inside face mask | -0.061 [-0.089, -0.031] | -0.056 [-0.084, -0.028] | 31/200 |
| Outside face mask | +0.566 [+0.514, +0.617] | +0.542 [+0.492, +0.591] | 163/200 |

The first column gives every source equal weight: calculate PSNR for each
image and region, then average paired differences across files and seeds.
The second instead pools squared error over the relevant pixels before
converting to PSNR in each arm and seed. Both estimates tell the same story.
Intervals use 10,000 paired bootstrap samples of source files and condition
on the two fitted seeds. The last column counts files with a gain in **each**
seed, not just a positive average across seeds.

## What this adds

The earlier final-checkpoint comparison reported mean FID of 78.55 without
Drifting versus 64.97 with Drifting, and KID of 0.02544 versus 0.00840.
Both used 678 training images as the real reference. Those figures have
not been recomputed against a second independent reference bank. They measure
distributional similarity; the regional audit asks a different question:
where did reconstruction of the *paired source* improve?

All 2,400 regional and whole-image PSNR values were recomputed from the
saved PNGs. The largest discrepancy from the archived evaluation was below
0.000006 dB. A separate calculation using the archived per-file measurements
reproduced the aggregate estimates and interval endpoints within 0.000001 dB.
This is a new analysis of completed runs, not new training or a new cohort.
The pairing unit is a source file, not a verified distinct person. These
results do not establish perceptual preference, a speedup, or superiority to
the original method.
