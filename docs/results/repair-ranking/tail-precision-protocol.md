# How stable is the DTD band conclusion to bootstrap simulation?

Numerical sensitivity only. After seeing the DTD C36 lower endpoint of
+0.003 against random, assess simulation error on BOTH DTD band contrasts.
No claim of independent data, no additional models, no other band or policy,
no extension to more favorable seeds. Do not replace the original C36
estimate, intervals or decisions. Pet is not the flagged DTD endpoint.

Use [the band protocol](review-band-protocol.md) unchanged, except for
ten new disjoint seed blocks. Each block uses PCG64(seed) for every integer
seed in 37601 through 37610 inclusive, 10,000 replicates per block, one
integers(0,k,size=(10000,k)) call per sorted category of size k. Same DTD
archive, masks, batch-specific ranking, fit weights, ties, within-photo
pairing and duplicate handling as C36. Compute linear 0.625% and 99.375%
percentiles of boundary minus flow and expected random minus flow on all
100,000 resamples pooled. Report per-block limits for transparency.

For each lower endpoint, bracket its ideal conditional bootstrap quantile
by order statistics 550 and 701 (one-based). For upper endpoints reflect
the indices in 100001. Check total binomial tail probability outside
550..700 for n=100000, p=0.00625; require <0.0025 for at least 99%
simultaneous Monte Carlo coverage over four endpoints by union bound.
These brackets concern numerical accuracy, not sampling of new images.
For ties the bounds are conservative. A positive lower endpoint is stable
to this check only if its entire bracket exceeds zero; similarly a negative
upper endpoint requires the entire bracket below zero. If a bracket crosses
zero, call the corresponding sign numerically unresolved. Report any
disagreement with the original signs and stop, regardless of outcome.

Use at most 15 CPU minutes per implementation, 50 MiB new persistent
storage each, no GPU, training, inference or acquisition. Check the pooling
arithmetic on a fixture before scoring. Independently reconstruct both
pooled intervals and brackets using the frozen C36 independent scorer.
