# Where the residual ensemble gains its advantage

**The trained direct prediction accounts for the gain on both datasets. At a matched center, the flow deviations scored better than the empirical residual draws.** This is a component swap on the saved predictions, not a new test cohort. The reported Oxford and DTD results below use the same six fitted heads, eight draws, two masks per photo, and original calibration. No model was loaded and nothing was retrained or tuned.

## Attribution of the original gain

Positive numbers lower energy score relative to the flow. Brackets are paired 95% intervals. The center and draw contributions add exactly to the original gain before rounding.

| Cohort | Flow minus empirical ES | Center contribution | Draw contribution | Center minus draw |
|---|---:|---:|---:|---:|
| Oxford | +0.002495 [+0.002096, +0.002891] | +0.003381 [+0.003097, +0.003665] | -0.000886 [-0.001145, -0.000626] | +0.004267 [+0.003898, +0.004637] |
| DTD | +0.001357 [+0.001192, +0.001534] | +0.002812 [+0.002691, +0.002932] | -0.001455 [-0.001585, -0.001322] | +0.004266 [+0.004081, +0.004450] |

![Center and draw contributions by dataset](conditional-flow-center-draw.png)

The **center** is the pixelwise mean of a case's eight returned patches. The **draw set** is the collection of eight whole-patch deviations from that mean; its scale and spatial structure are both retained. Swapping these components between the two methods gives two possible swap orders. Each contribution averages its two matched changes. A negative contribution offsets the other component's gain.

## The crossed scores

F = flow center or deviations; E = empirical ensemble center or deviations; P = the separately saved trained direct point. The **first** symbol is the center. Only FF and EE are the original returned ensembles. Lower is better.

| Cohort / treatment of swapped pixels | FF | FE | EF | EE | PF | PE |
|---|---:|---:|---:|---:|---:|---:|
| Oxford / before re-clipping | 0.072224 | 0.073339 | 0.069072 | 0.069729 | 0.068896 | 0.069565 |
| Oxford / clipped + RGB8 rounded | 0.072224 | 0.073209 | 0.069048 | 0.069729 | 0.068796 | 0.069442 |
| DTD / before re-clipping | 0.089062 | 0.090806 | 0.086540 | 0.087705 | 0.086531 | 0.087677 |
| DTD / clipped + RGB8 rounded | 0.089062 | 0.090711 | 0.086503 | 0.087705 | 0.086430 | 0.087600 |

The lowest observed score in all four rows was **PF**: the saved direct prediction plus the flow's centered deviations. This identifies a candidate hybrid to test on fresh photos, not a separately validated model. The two test cohorts were already exposed.

## Does the trained point tell the same story?

The returned empirical ensemble's mean need not equal the direct predictor: its individual draws were clipped and rounded when first saved. We therefore repeated the swap using the literal saved direct point. The remainder below is the difference between re-centering the empirical deviations at that point and the original empirical ensemble. The two point-based contributions plus this remainder recover the full observed gain.

| Cohort | Direct-point center | Draw set at matched centers | Remainder | RMS difference between centers (RGB8) |
|---|---:|---:|---:|---:|
| Oxford | +0.003551 [+0.003285, +0.003816] | -0.000892 [-0.001151, -0.000636] | -0.000164 [-0.000286, -0.000041] | 2.005 |
| DTD | +0.002830 [+0.002713, +0.002949] | -0.001445 [-0.001576, -0.001312] | -0.000028 [-0.000074, +0.000017] | 1.725 |

## Dependence on center and clipping

The four conditional swaps show whether either change works at both settings of the other factor. The interaction is the difference between the center gain at flow deviations and the center gain at empirical deviations.

| Cohort | Center gain at F draws | Center gain at E draws | Draw gain at F center | Draw gain at E center | Interaction |
|---|---:|---:|---:|---:|---:|
| Oxford | +0.003152 [+0.002877, +0.003427] | +0.003610 [+0.003314, +0.003908] | -0.001115 [-0.001371, -0.000859] | -0.000657 [-0.000933, -0.000385] | -0.000459 [-0.000566, -0.000353] |
| DTD | +0.002522 [+0.002404, +0.002638] | +0.003101 [+0.002976, +0.003227] | -0.001744 [-0.001873, -0.001616] | -0.001165 [-0.001302, -0.001025] | -0.000579 [-0.000620, -0.000538] |

Before re-clipping, a swap preserves the chosen center and deviation set exactly, but some hybrid channel values can fall outside [0,255]. We also repeated the entire analysis after clipping and rounding the hybrids back to RGB8.

- **Oxford:** 3.11% of FE and 2.79% of EF channel values needed clipping. After clipping and rounding: center +0.003328 [+0.003046, +0.003610]; draws -0.000833 [-0.001094, -0.000572].
- **DTD:** 2.74% of FE and 2.49% of EF channel values needed clipping. After clipping and rounding: center +0.002783 [+0.002663, +0.002903]; draws -0.001426 [-0.001556, -0.001293].

## Scope and reproducibility

All 128 original Oxford photos (8 species) and 1,752 original DTD photos (47 texture categories) were included. Each photo contributes the mean over both masks and all three fits; category means receive equal weight. Intervals use 10,000 whole-photo paired resamples within each fixed category. The diagonal point estimates match the prior reports; their interval endpoints differ slightly because this swap analysis used separately frozen bootstrap seeds. No pooling across datasets, and the 12 reported contrasts are not 12 independent tests.

Verification checked the archive hashes, truth tiles, both original score diagonals, every hybrid case, and aggregate contributions and intervals with independent scoring arithmetic. Factors describe these returned RGB8 distributions: they do not identify a latent training mechanism, separate draw amplitude from draw shape, or establish human preference.

[Aggregate results and hashes](conditional-flow-center-draw.json) · [Reusable NumPy swap scorer](ensemble_swap.py) · [Original Oxford study](conditional-flow-transfer.md) · [DTD replication](conditional-flow-dtd-replication.md)
