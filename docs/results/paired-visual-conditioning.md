# Does matching a visual embedding to the training photo improve restoration?

A frozen LaMa restorer with a small trainable adapter improved masked pixel fidelity over unchanged LaMa. But training the adapter with the **correct** photo embedding added only +0.043 dB over training with deliberately shuffled embeddings. Its interval includes zero and excludes the prespecified useful gain of +0.25 dB. We therefore do not attribute the improvement over unchanged LaMa to learning the correct photo-embedding pairing.

## Matched experiment

We used native 160 x 160 crops from Caltech-101 object photos: 256 training files across eight categories, 64 development files across four other categories, and 144 held-out files across six more categories (24 files each). Each photo supplied two missing 48 x 48 squares in separate views: one centered, one offset. Filenames were not treated as evidence of independent object instances. A hash and perceptual near-duplicate screen included 368 files used in earlier studies; overlap with model pretraining is unknown.

The two arms used the same frozen big-LaMa and CLIP ViT-B/32 visual encoder. A small head mapped a global embedding computed from **visible pixels only** to eight decoder-group adjustments and three RGB biases. Within each of five paired seeds the arms shared initial weights, input photos and masks, 256 minibatches, optimizer, masked L1 loss and final-checkpoint rule. The sole training difference was a nonzero cyclic shift of the embeddings within each minibatch. At evaluation both fitted arms received correctly paired embeddings. The unchanged pretrained model and Telea (radius 3) were included without adaptation. Before fitting, unchanged LaMa qualified on development photos at 19.270 dB vs 16.025 for Telea; all ten fitted heads passed the subsequent development and checkpoint checks.

## Held-out results

| Method | Masked RGB8 PSNR, dB (higher is better) | Whole-photo LPIPS (lower is better) |
|---|---:|---:|
| Unchanged Telea | 17.713 | 0.098380 |
| Unchanged LaMa | 19.015 | 0.031286 |
| Training-shuffled adapter | 19.218 | 0.031453 |
| Aligned adapter | 19.260 | 0.031454 |

| Paired comparison | PSNR gain in dB [95% interval] | LPIPS gain [95% interval] |
|---|---:|---:|
| Aligned minus training-shuffled | +0.043 [-0.013, +0.100] | -0.000001 [-0.000117, +0.000115] |
| Aligned minus unchanged LaMa | +0.245 [+0.188, +0.303] | -0.000168 [-0.000385, +0.000040] |

In the second table positive values favor aligned training. LPIPS gains therefore reverse the subtraction used for PSNR. We averaged masks and paired fits within each photo, then resampled whole photos within each of the six fixed categories (10,000 paired replicates). The intervals condition on the five fitted seed pairs and six categories; neither views nor seeds were counted as new photos. The primary decision required the lower bound to exceed +0.25 dB **against both controls**. The comparison against the shuffled control rules out this joint criterion; it does not establish exact equivalence. Whole-photo LPIPS was a prespecified secondary metric and is not a human preference measure.

The PSNR gain over shuffled training ranged from +0.010 to +0.067 dB across paired seeds, and from -0.064 to +0.118 dB across test categories. Seen pixels were copied unchanged. Independent scoring reproduced the primary estimates and intervals from 3,456 saved predictions; two LPIPS implementations agreed to within 2.98e-8.

## Compute and interpretation

On one local Apple CPU/GPU setup, single-photo endpoint p50/p95 was 87.5/110.5 ms for native LaMa and 82.1/91.9 ms for the aligned adapter pipeline (32 interleaved development pairs after warmup). These are timings for different code paths, not evidence that adding CLIP accelerates LaMa. Mean cached-feature training-loop time per fit was 0.195 s aligned and 0.177 s shuffled; these times exclude backbone feature extraction.

This is an object-photo inpainting ablation of **global visual conditioning at the final decoder projection**. It is not a test of language conditioning, spatial-token conditioning, diffusion or flow matching, or the original paper's biometric endpoint. The shuffled arm can still learn a generic correction. A constant-input trainable head would directly test that explanation; this experiment did not include one.
