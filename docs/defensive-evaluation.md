# Reporting biometric verification results

This checklist is for offline defensive evaluation on approved data. The
accompanying tool summarizes aggregate decisions from an already frozen
verifier. It does not load a recognizer, generate examples, or choose thresholds.

## Define the operating point

- Record the recognizer and weights revision, preprocessing, score direction,
  threshold, and tie rule before evaluating the test split.
- Keep calibration and test probes and trials separate. State whether the
  enrollment gallery is fixed or held out. Verify any claimed identity
  separation from provenance, not file hashes; when identity labels are
  unavailable, distinct images alone do not establish identity independence.
- For each operating point, report calibration and test denominators, false
  accepts among impostor comparisons, and false rejects among genuine
  comparisons. Distinguish ordinary impostor comparisons from specially
  constructed inputs; do not pool them into one false-accept rate.
- An inherited cutoff is a fixed score threshold, not evidence that the same
  false-accept rate holds on a new dataset or recognizer. Zero observed errors
  do not establish zero risk.

## What is held out: the probes or the gallery?

A **fixed-gallery** evaluation asks how the frozen verifier handles new probes
against these particular enrollment templates. Declare that deployment before
testing. The gallery may then retain the same templates and use the very same
enrollment images in calibration and test. Reuse in the enrollment role is
not by itself leakage. Keep test probes and their decisions out of calibration,
and report performance conditional on that gallery.

**Fictional example (symbols only).** Pair each of three calibration probes
with each of seven templates: 21 ordered `(probe, template)` pairs. Pair five
new test probes with the same seven templates: 35 test pairs. None of the
35 pairs occurred in calibration because every test probe is new. Yet **0 of
35 test trials** use a template absent from calibration. This is a count of
trial coverage, not zero errors on unseen templates: there were no such trials.
Nor are the 35 comparisons 35 independent observations: each test probe
appears seven times.

For **unseen-template** transfer, hold out enrollment templates from
development and calibration, and report how many test trials use those
templates. Use consistent template keys across splits; renaming a template
does not make it new. For **unseen-identity** transfer, also verify from
authorized provenance that the enrolled identities were absent from those
earlier sets in either role. Different images can represent the same person;
without that provenance, report identity overlap as unknown.

Report aggregate overlap separately for probes, templates, and ordered pairs.
If probe identities are known, report their overlap separately too: a new
probe image need not come from a new person. These counts do not identify
people, calibrate a threshold, or establish that a false-accept rate (FAR)
carries over to a different gallery.

## Make uncertainty and comparisons auditable

- Reusing identities or images creates dependent comparisons. Estimate
  uncertainty at the independently sampled unit. If that unit cannot be
  established, report descriptive rates only. Do not treat every pair or
  every training seed as independent.
- For matched conditions, preserve all paired cases, report exclusions and
  failures, and analyze paired differences. Separate quality metrics from
  verification metrics and state the dataset size for distributional metrics.
- For speed comparisons, separate training, preprocessing, inference, and
  postprocessing. Report hardware, precision, resolution, batch size, warmup,
  and elapsed-time distribution. A step count is not a measured speedup.
- Keep raw face data, identity labels, scores, and generated examples out of
  public PRs unless explicitly approved and permitted by the data terms.

## Aggregate-only example

Pass counts from a single prespecified test operating point:

```sh
python3 tools/verification_summary.py --false-accepts 1 --impostor-trials 500 \
  --false-rejects 4 --genuine-trials 200
```

The JSON includes numerators, denominators, rates, and empirical rate
resolution (one event divided by the denominator). For *independent binomial
trials only*, add `--independent-trials` to request pointwise 95% Wilson
intervals. The tool cannot establish independence or validate calibration.
The example counts are synthetic.

## Matched before/after decisions without identity labels

When both conditions were applied to the same eligible comparisons, count
the paired decisions, not just how many were accepted in each condition.
Match on a stable comparison key and reject duplicate keys upstream. Freeze the
eligible roster and threshold/tie rule first. Count a pair as complete only if
both decisions were observed; log the reasons for missingness separately.
Keep genuine, ordinary impostor, and specially constructed inputs separate
where those designations are known. Subtracting two single-condition reports
with different denominators is not a paired analysis. Comparing their Wilson
intervals is not a paired test.

Synthetic example: 10 eligible pairs, 8 complete. Of the complete pairs, 2
were rejected twice, 3 changed from rejected to accepted, 1 changed from
accepted to rejected, and 2 were accepted twice.

```sh
python3 tools/paired_decisions.py --eligible 10 --both-rejected 2 \
  --newly-accepted 3 --newly-rejected 1 --both-accepted 2 \
  --before-only 1 --after-only 0 --neither-observed 1
```

Change means *after minus before*: a positive value means more accepts,
not necessarily greater accuracy. Three of eight complete pairs were accepted before and five after: a change
of **+25 percentage points**, although **four of eight** decisions changed.
For all 10 eligible pairs, the change could range from **0 to +40 percentage
points** if nothing is assumed about the two incomplete pairs. These are
worst-case bounds, not sampling confidence intervals. If no pair is complete,
the complete-pair fractions are undefined (`null` in JSON). Do not infer the
four cells from marginal totals, count unobserved decisions as rejects, or
interpret acceptance as correctness. Without verified genuine/impostor labels
this table does not measure FAR, FRR, or legitimate-user utility.

The last three options describe where decisions were observed, not whether
they were accepts. Provide all three and reconcile them to the roster when
available; omit all three to report the breakdown as unknown, not zero.
If observation depends on the condition, the change among complete pairs
need not represent the change on the full eligible roster.
The bounds use only the complete-pair table and treat each incomplete pair's
change as unknown. They do not use any one-sided decision values. They bound a
binary change *if both decisions could be obtained*. If failure itself is a
system outcome, report those failures directly; do not silently impute them.
All figures are descriptive for this roster and operating point.
