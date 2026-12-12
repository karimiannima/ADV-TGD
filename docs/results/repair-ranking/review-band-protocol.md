# Does flow help on the borderline cases?

Post-hoc fixed-policy stress test, after C32/34/35, not a fresh holdout.
Do not fit weights or adjust any spread. Same DTD and Pet sources, checks,
point, two masks, three fits and full-patch RMS as C32. No training or
inference. Uses only local CPU, <1 hour and 200 MiB new persistent space.
This is not a general conditional independence or human review test.

For each cohort, mask and fit sort by C32 boundary mismatch (smaller first,
ties by roster index). Keep the first floor(0.70*n), flag everything after
floor(0.90*n). This fixes 80% of decisions without flow. In the remaining
20-percentage-point band around the original cutoff keep just enough
photos to reach floor(0.80*n) total. Compare (1) continuing the original
boundary ranking, (2) ranking the band by C35 mean RMS distance of the
eight flow draws from the direct point (ties by roster index), (3) the
expected error under a uniform random choice within this band, and
(4) using the C34 visible-only edge score to rank the band. For reference
only compute the nondeployable oracle using true errors in this band.
No label information enters the other four rankings.

Primary gains in full retained error: boundary alone minus the flow
tiebreak; random-band expectation minus the flow tiebreak. Positive favors
flow. Two contrasts x two cohorts. Compute linear 0.625, 99.375 percentile
intervals on 10,000 paired whole-photo bootstrap replicates within sorted
fixed categories per cohort (PCG64 seeds 3617 and 3619, one call per
category, as C32). Re-form the band, rerank including copies, reuse one
resample for all fits and masks, then equally average six risks. Report
per-fit results and the visible-only variant descriptively.

If the lower bounds against random exceed zero on both datasets, report
evidence that flow ranks difficulty inside this coarse band. Only if both
lower bounds against boundary exceed zero is there a directional case to
replace the boundary rule in this policy. For a material gain require both
above the C32 one-RMS-level screen. Check that even the oracle has room
to clear that screen, otherwise do not interpret a missed threshold as
specific to flow. Negative upper bounds favor the named comparator. Do not
search other band widths, thresholds, or selection rules after results.
Check aggregates against an independent raw-score reconstruction.
