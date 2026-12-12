# Does a more direct flow estimate of loss change the ranking result?

C32 found that agreement among flow draws alone was a weak warning signal.
A stronger competitor forecasts the error of the *actual point prediction*
by averaging RMS distances from that point to each native flow draw. The
draws are not assumed to be calibrated conditional samples. Unlike centered
dispersion, this detects disagreement between the direct and flow centers.
Do not change the saved predictions, masks, training or scores to favor a rule.

Use the exposed C32 rosters, batches, ties, retention counts, controls and
full-patch direct risk. Rank by mean of eight RGB8 RMS distances from the
direct point to each corresponding native flow draw (not to the hybrid).
Compare against the original C32 cross-boundary squared difference (seam)
and the C34 visible-only control (same 192 adjacent pairs, one pixel
outward). Positive = flow-estimated-loss ranking risk minus comparator
risk; lower risk is better. Four two-sided Bonferroni percentile intervals
using C32 paired reranking, seeds 3517 and 3519, 10,000 replicates, linear
0.625 and 99.375 percentiles. Report the change vs original flow dispersion
descriptively. Record fit sensitivity. If lower limits vs seam exceed 1.0
RGB8 level on both, retain the narrow finding even against the stronger
competitor. If not, qualify it; an upper limit below zero is a reversal.
No new confirmatory data. No learned risk regression, calibrated claims or
latency conclusion. CPU under one hour, 250 MiB new persistent storage.
Independently recompute the comparisons and uncertainty from saved inputs.
