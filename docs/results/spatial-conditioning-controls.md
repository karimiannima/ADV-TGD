# Do spatial visual features help object restoration?

The data rule out the prespecified claim of a +0.25 dB advantage over both matched controls.
Correctly positioned CLIP descriptors gained +0.215 dB versus a trainable constant-input head and -0.006 dB versus training with the same descriptors deliberately scrambled within each photo.

![Mean paired PSNR gains and their 95% intervals against two matched controls and unchanged LaMa. A separate row rotates the input to each already-trained spatial head.](spatial-controls.png)

## Design

This follow-up to the [global embedding experiment](paired-visual-conditioning.md) used 448 new native-resolution Caltech-101 object and plant photos. The eight training categories (256 files), four development categories (48 files), and six held-out categories (144 files) do not overlap. No previously tested category was reused. The exact and near-duplicate screen included 832 earlier photos. This convenience sample was curated for subject matter; distinct object instances and disjointness from pretraining are not guaranteed.

Every 160 x 160 crop contributed two views: a centered missing 48 x 48 square and a balanced offset square. The frozen big-LaMa decoder and frozen CLIP ViT-B/32 saw no target pixels. A shared small head mapped masked-photo CLIP patch descriptors on a 4 x 4 grid to bounded decoder corrections. All fitted arms had the same head architecture, paired initializations, data, masks, loss, optimizer and 256 updates per seed. Five seed triples produced 15 fits. The final checkpoints were used without test-set tuning.

The constant head saw the same vector everywhere and can only learn a generic decoder correction. The spatial head saw correctly positioned features. The training-scrambled head saw the same photo and descriptor multiset, but every feature went to a wrong cell at each update. Both spatially informed heads were evaluated with correctly arranged inputs. Unchanged LaMa required no fitting.

## Results

| Method | Masked RGB8 PSNR (higher is better) | Whole-photo LPIPS (lower is better) |
|---|---:|---:|
| unchanged LaMa | 18.137 dB | 0.034550 |
| constant input | 18.269 dB | 0.035255 |
| correct spatial input | 18.484 dB | 0.034958 |
| training-scrambled input | 18.490 dB | 0.034938 |

| Comparison | PSNR gain [95% interval], dB | LPIPS gain [95% interval] |
|---|---:|---:|
| Spatial minus constant | +0.215 [-0.076, +0.717] | +0.000297 [+0.000113, +0.000489] |
| Spatial minus training-scrambled | -0.006 [-0.027, +0.011] | -0.000020 [-0.000070, +0.000029] |
| Spatial minus unchanged LaMa | +0.346 [+0.143, +0.680] | -0.000408 [-0.000652, -0.000178] |
| Constant minus unchanged LaMa | +0.131 [-0.113, +0.313] | -0.000705 [-0.000956, -0.000454] |

Positive gains favor the first method; LPIPS gains reverse the subtraction because lower distance is better. These are stratified whole-photo percentile intervals from 10,000 paired resamples after averaging layouts and fits per photo. Categories have equal weight; the intervals condition on these six categories and five fits. A useful effect required lower bounds above +0.25 dB versus both constant and training-scrambled inputs. LPIPS is secondary, not a human preference measure, and includes the 91% of pixels copied unchanged.

The spatial adapter improved masked PSNR over native LaMa on 135/144 photos, but its mean whole-photo LPIPS distance was higher (worse) by 0.000408. The constant adapter also improved masked PSNR on 132/144 photos. Neither an improvement over the frozen model nor a loss after deliberately rotating inputs establishes the usefulness of training with the correct spatial assignments.

## Is the location itself useful?

Rotating the descriptor grid by 180 degrees with the spatial weights held fixed gave a correct-minus-rotated difference of +0.104 dB [+0.043, +0.208]. This tests what the trained head uses at inference, separately from whether it is a better restoration method.

The spatial-minus-constant mean ranged from -0.056 to +0.284 dB when dropping one test category at a time. For spatial minus training-scrambled, that range was -0.011 to +0.003 dB. The [aggregate results](spatial-controls-summary.json) also report layout-specific effects, file win/tie/loss counts and leave-one-seed-out ranges; none change the decision rule.

Independent scoring checked 4,608 standard predictions and 1,440 rotated-control predictions. Two AlexNet LPIPS implementations agreed to within 1.3e-07. Reloading all 15 checkpoints and replaying both masks on two fixed files per test category produced 504 checked patches, with maximum RGB8 difference 0/255.

These results apply to a small modulation head at the final projection of a fixed object-photo restorer, not a comparison of all spatial conditioning methods, an experiment on diffusion or flow matching, or a result for biometric verification.

## Post-hoc check: can a few easy patches distort the average?

After seeing a large category-level contrast, we checked the effect of the PSNR ceiling on the saved predictions. Spatial beat constant on only 44/144 photo averages despite the positive mean difference. Spatial and training-scrambled each had 5 exact patch predictions out of 1440 across seeds and layouts; the constant head had 0. In the primary analysis an exact RGB8 match scores 120 dB by the frozen MSE floor.

We kept every photo and recomputed mean differences with three lower ceilings. These are sensitivity analyses, not replacement primary results.

| Per-patch PSNR ceiling | Spatial minus constant | Spatial minus training-scrambled |
|---|---:|---:|
| 40 dB | -0.059 dB | +0.005 dB |
| 50 dB | -0.061 dB | +0.002 dB |
| 60 dB | -0.049 dB | +0.002 dB |
| 120 dB | +0.215 dB | -0.006 dB |

Masked mean absolute RGB8 error, which does not give a perfect patch a special logarithmic score, was 24.704 for constant, 24.925 for spatial, 24.975 for training-scrambled, and 25.448 for native LaMa (lower is better). The constant-versus-spatial ranking depends on the metric, but none of the ceilings suggests a material benefit from training with the correct assignment.
