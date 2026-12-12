# Reproduce the decision checks

From this directory, use Python 3.11+ and NumPy (tested on Python 3.13 and NumPy 2.5).
The [aggregate JSON](results.json) contains the complete contrasts, signs,
intervals and fit sensitivities; no photo rows. The first command checks
arithmetic including fit weighting, contrast orientation, consistent
controls across studies and the original prospective fit results. It also
checks the printed numbers in each table in [the note](README.md). It
**cannot** reconstruct ranks, intervals or independence from aggregates.
With Matplotlib installed, `python3 -B plot_ranking.py` regenerates the
figure from the same JSON.

```sh
python3 -B check_results.py
python3 -B selective_risk.py
python3 -B boundary_control.py
python3 -B flow_risk.py
python3 -B review_band.py
python3 -B tail_precision.py
python3 -B rendered_spread.py
python3 -B relative_risk.py
python3 -B ../shape_scale.py
```

The last eight commands run synthetic checks. The [original conditional-flow
experiments](../conditional-flow-transfer.md) supplied the same fixed fits for
all studies. The analyses were specified before their respective scoring
passes on **already seen** cohorts, not externally preregistered:

1. [Initial warning rules](selective-risk-protocol.md) (C32).
2. [Pet matched spread](../pet-spread-protocol.md) (C33), using the existing
   [four-cell definitions](../shape-scale-protocol.md), shape first and
   target spread second. FF now denotes the recentered hybrid, **not** the
   original native flow in the earlier center-swap experiment.
3. [Centered core and visible-only edge](boundary-control-protocol.md) (C34),
   motivated by the initial ranking result.
4. [Direct-to-flow distance](flow-risk-protocol.md) (C35), a follow-up to
   dispersion. This is not an estimate of calibrated posterior risk.
5. [Borderline cases](review-band-protocol.md) (C36), a fixed reranking
   rule to measure incremental information in the middle band.
6. [Simulation precision](tail-precision-protocol.md) (C37), a numerical
   sensitivity check on both DTD contrasts prompted by the small lower
   bound. [Separate results](tail-precision.json) store the original
   contrast order. Brackets are indexed by endpoint, rank, then contrast.
   For portability, the released binomial check uses integer arithmetic
   before final division. An initial log-gamma calculation differed by
   1.31e-10 in tail probability. No resamples or quantiles changed.
7. [Expected credit after rendering](rendered-spread-protocol.md) (C38).
8. [Relative error and the remaining absolute comparison](relative-risk-protocol.md)
   (C39). Both appear in [sensitivity.json](sensitivity.json) and the
   [sensitivity report](sensitivity.md). C38 fit columns: lottery, nearest.
   C39 limits: lower then upper, contrasts in protocol order.

## With the original authorized archives

Set DTD and PET to the corresponding original C17 and C19 output directories
(VERIFIED.json, ROSTER.json, test.npy and shards; also CASES.npz for Pet).
The scripts check the fixed receipts and inputs. They do not fetch data,
regenerate model outputs, or need GPU access. These archives are not in this
PR; downloading the datasets alone does not reproduce the saved models.
Use a new output directory. From this directory:

```sh
set -eu
: "${DTD:?set the C17 path}" "${PET:?set the C19 path}"
out=$(mktemp -d)
for study in DTD Pet; do
    archive=$DTD
    if [ "$study" = Pet ]; then archive=$PET; fi
    python3 -B selective_risk.py --study "$study" --archive "$archive" --out "$out/selective_risk-$study.json"
    python3 -B boundary_control.py --study "$study" --archive "$archive" --reference "$out/selective_risk-$study.json" --out "$out/boundary_control-$study.json"
    python3 -B flow_risk.py --study "$study" --archive "$archive" --reference "$out/boundary_control-$study.json" --out "$out/flow_risk-$study.json"
    python3 -B review_band.py --study "$study" --archive "$archive" --reference "$out/flow_risk-$study.json" --out "$out/review_band-$study.json"
    python3 -B relative_risk.py --study "$study" --archive "$archive" --out "$out/relative_risk-$study.json"
done
PYTHONPATH=.. python3 -B pet_spread.py --archive "$PET" --out "$out/pet_spread.json"
python3 -B tail_precision.py --archive "$DTD" --out "$out/tail-precision.json"
python3 -B rendered_spread.py --archive "$PET" --out "$out/rendered_spread.json"
python3 -B check_results.py --replay "$out"
```

The replay compares every field of the three result JSON files to the supplied runs
(absolute tolerance 1e-10). CPU timing and local audit metadata are not
result fields. Fit order 11, 29, 47; mask order center, offset. All
interval arrays store lower then upper, in the corresponding contrast
order. For C32, the five contrasts use the rule order without flow. For
C34 and C35, the two contrasts use the last two rules as comparators;
C34 subtracts the first rule from each comparator, C35 the reverse.
C33's lower_upper axes are bound, regime, effect, with regime and effect
labels directly in the JSON.
C36 reports boundary minus flow and expected random-band risk minus flow.

## Independent reconstruction

Separate implementations reconstructed the reported comparisons from
the original archives. They checked 551 numeric entries across C32-C39
(146, 105, 42, 36, 60, 66, 22, 74 respectively), including repeated
values and counts. Maximum discrepancy among those comparisons was below
7e-14. These are audit counts, not numbers of independent observations.
The initial log-gamma error described above concerns an additional
binomial constant, not a sampled endpoint. The exact value was also
checked via a decimal probability recurrence.

The pinned parent receipt SHA-256 values are in
[selective_risk.py](selective_risk.py). C37 used only the DTD receipt
`e717f7c6809a1f97041880faee12fffda230ea40577d1422b7bf4322ffc726c2`.
Independent C37 reconstruction covered all ten seed blocks, pooled
limits and endpoint brackets. SHA-256 of that local verification record:
`f0688e8f0618f5458b6d77bd3ce836336f1f986976bc27e95b218c7390d913fe`.
The record hash identifies the audit; it is not a substitute for the
archives needed for a new independent replay.
