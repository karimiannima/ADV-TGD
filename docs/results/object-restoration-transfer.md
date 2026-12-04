# Does adding Drifting improve restoration on new object categories?

Not on the tested restorers. On 96 previously unevaluated Caltech-101 object
photos, the plain L1 model recovered the missing pixels more faithfully on
average than its matched L1 + Drifting counterpart. A separate perceptual
distance check favored plain L1 as well. This is a test of a small
unconditioned object restorer, not a rerun of the face-image redesign, and
does not contradict that redesign's measured whole-image source-fidelity gain.

| Fixed method | Masked PSNR (dB; higher is better) | Full-image LPIPS (lower is better) | Patch-only LPIPS (lower is better) |
| --- | ---: | ---: | ---: |
| Plain L1 | 13.43 | 0.13733 | 0.56477 |
| L1 + Drifting | 13.23 | 0.14106 | 0.59499 |
| Telea | 15.03 | 0.11207 | 0.35071 |
| Pretrained LaMa | 16.79 | 0.03546 | 0.08409 |

**Primary comparison.** Masked PSNR changed by -0.202 dB for Drifting minus
plain L1 (95% paired file bootstrap interval -0.338 to -0.068). The upper
limit falls below the predeclared +0.25 dB minimum useful gain. Effects for
the three paired seeds were -0.740, -0.039 and +0.173 dB. The loss did not
hurt every seed. Effects were negative for each category: accordion -0.165,
bonsai -0.327, chandelier -0.233 and grand piano -0.084 dB. Centered and
translated views gave -0.192 and -0.212 dB, respectively.

**Secondary question.** Could Drifting improve perceptual distance despite
the lower PSNR? After the pixel result, but before computing any LPIPS
score on these outputs, we specified a follow-up using the
[LPIPS authors' implementation](https://github.com/richzhang/PerceptualSimilarity)
(AlexNet, learned v0.1 calibration). Full-image LPIPS increased by 0.00373
with Drifting (95% interval +0.00220 to +0.00542); isolated native-size
patch LPIPS increased by 0.03022 (+0.02530 to +0.03530). Higher is worse.
The full canvas was 90.23% identical visible pixels. Neither measure is a
human preference judgment. LaMa had the best average of these three metrics;
its pretraining was not matched, so this is a practical baseline rather
than evidence that isolates an architectural difference.

**Design and checks.** The two loss arms shared the one-pass architecture,
training data, minibatches, initialization within seed, and training budget.
No model was retrained for this evaluation. Each test category contributed
24 distinct source files, screened by exact and perceptual hashes against
earlier split files and one another. Each source contributed two native
128-by-128 views of exactly the same missing 40-by-40 RGB pixels. Translating
the viewport changes available context as well as hole position. The interval
resamples files within each fixed category, keeping seeds and views paired
(10,000 draws); it does not estimate uncertainty over new categories or
training runs. Hash screens cannot establish unique object instances or
third-party pretraining disjointness.

The inference check changed the concealed ground truth on a synthetic fixture,
at both mask locations, without changing any prediction. Each of 1,536
saved predicted patches was independently rescored from RGB8. All 3,072
LPIPS values were also reproduced directly from the AlexNet features and
linear calibration weights to within 0.0000002. This result limits a general
restoration claim; it is not evidence against every use of Drifting.
