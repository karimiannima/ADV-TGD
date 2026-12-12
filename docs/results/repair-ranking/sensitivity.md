# Does the result depend on clipping or texture?

These are two retrospective stress tests of the [restoration note](README.md),
not additional holdouts. They use saved outputs, the original rankings and
the same three fits. Both questions arose after seeing earlier results.

## A score gap is not an explanation

The energy score of eight draws is their average normalized RMS distance to
truth, **minus** a diversity credit based on their pairwise distances. The
[initial Pet control](README.md#does-flow-still-help-when-the-spread-is-matched)
matched that credit before clipping. After rendering, the hybrid had a
credit of 0.048612 versus 0.047826 for the empirical control. The credit
difference (0.000786) accounts arithmetically for about 93% of the
0.000848 score gap. Only 0.000063 came from the distance term, up to
rounding. Before rendering, the difference was 0.000894 at equal credit.

**Would the advantage disappear at matched returned credit?** We tested
this on every Pet photo, both masks and all three fits (21,738 cases).
Each control uses the same direct prediction, before clipping, as the
hybrid. Without looking at truth, find adjacent empirical scales on a
fixed grid whose returned credits bracket the hybrid's. Choose the
probability of returning each complete eight-draw set so its expected
credit matches. Evaluate that expectation exactly, without drawing a
random set or pooling sixteen draws. See the [frozen rule](rendered-spread-protocol.md).

| Pet comparison, RGB8 output | Energy score | Diversity credit | Distance to truth | Gain for hybrid |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.087460 | 0.048612 | 0.136071 | reference |
| Empirical, matched before rendering | 0.088308 | 0.047826 | 0.136134 | 0.000848 |
| Empirical, matched in expectation after rendering | 0.088291 | 0.048612 | 0.136902 | 0.000831 |
| Empirical, nearest returned credit | 0.088291 | 0.048612 | 0.136902 | 0.000831 |

The primary gain was **0.000831 [0.000807, 0.000855]**. It was positive
for fits 11, 29 and 47 (+0.000825, +0.001006, +0.000663). The interval is
above the descriptive half-gap reference of 0.000424 but well below the
0.002 engineering reference. This is a 95% paired percentile interval from
10,000 whole-photo resamples within breed, with 37 breeds equally weighted
and fits held fixed. The expected credit discrepancy was below 1e-11 on
every case. The deterministic nearest choice did not match exactly
(maximum discrepancy 0.0001875).

The key distinction: **rescaling changes both terms of the score**. The
control gained diversity credit but also moved farther from truth. A
breakdown of the old score could not predict the size of this intervention.
Matching returned credit in expectation did not erase the small gain.
This does not isolate shape alone: the returned means can move during
clipping, the match is not exact for each sampled set, and these controls
require the flow's own spread. They do not replace the prospective test
against the original empirical alternative.

## Are edge scores just picking smooth images?

We kept the selected subsets fixed and changed only the loss. Divide each
patch's error by the RMS contrast of its visible four-pixel frame, after
subtracting per-channel means. We floored the denominator at one RGB8
level (4 of 3,504 DTD frames; 1 of 7,246 Pet). This gives smooth regions
more weight. It is a sensitivity check, not a perceptual metric or a
guarantee of independence from texture.

Mean retained **relative** error of the first rule minus the second.
Positive favors the edge rule. At 80% retention:

| Relative comparison | DTD [adjusted interval] | Pet [adjusted interval] |
| --- | ---: | ---: |
| Variation minus boundary | 0.01163 [-0.00006, 0.02336] | 0.01632 [0.01121, 0.02127] |
| Variation minus visible edge | 0.02945 [0.01747, 0.04039] | 0.02143 [0.01656, 0.02670] |
| Distance minus boundary | 0.01267 [0.00087, 0.02444] | 0.01466 [0.00974, 0.01968] |
| Distance minus visible edge | 0.03049 [0.01898, 0.04189] | 0.01976 [0.01481, 0.02509] |

The visible-only rule beat both tested flow warnings in both cohorts even
under this loss. **Not every edge result survived.** The DTD boundary
comparison against flow variation crossed zero. We cannot conclude that
all eight differences are positive, or that texture plays no role.

The [protocol](relative-risk-protocol.md) used 10,000 paired within-category
photo resamples with reranking. Intervals are 99.375% for the family of
eight. As a separate, secondary family we also filled the missing **absolute**
error comparison: flow variation minus visible edge, 4.00 [3.50, 4.53] on
DTD and 2.16 [1.96, 2.36] on Pet (97.5% intervals). As in the original
note, these adjustments are within each family, not across follow-ups.

See [reproduction instructions](REPRODUCE.md) and [aggregates](sensitivity.json).
