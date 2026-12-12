# Does the pattern of the variations matter at equal spread?

Post-hoc extension of the Flowers and DTD [matched-spread design](shape-scale-protocol.md)
to the already analyzed Oxford-IIIT Pet set. No new photos, draws,
training, inference, hyperparameters or model selection. Uses the original
3,623 photos in 37 breeds, both masks, fits 11/29/47, and eight returned
RGB8 draws per arm. All calculations here condition on those fitted models.
Budget: 2 local CPU hours, 500 MiB new storage, no GPU. No identity data.

Question: at a common direct prediction, does a flow draw pattern improve
the finite energy score even when the empirical variations receive the
flow's scalar spread? Equal spread is an explanatory control, not a
flow-free method: the target spread itself can require generating flow draws.

Use exactly the four cells, distance, diversity credit, rescaling, clipping,
rounding, sign, and five contrasts from the linked design. FF uses the flow
pattern at its native spread; EF uses the centered empirical pattern at
the same flow spread. FE and EE target empirical spread. **EE is recentered,
not the empirical delivery in the original Pet comparison.** Before clipping,
matching spread makes the credit terms equal. After rendering, recompute
the credit; do not assume equality. Require FF after rendering to reproduce
every original hybrid score within 1e-11. Include all cases, fail on broken
parent hashes, changed truth, undefined scaling or missing cells.

Primary: EF minus FF **after RGB8 rendering**. This targets the reviewer's
question about the actual delivered outputs. Average masks and fits within
photo, then photos within breed and breeds equally. Secondary: the same
contrast before rendering, the other target, shape and scale averages and
total in both regimes, plus each fit separately. Compute 10,000 paired
photo resamples within sorted breeds, original row order, PCG64 seed 3319,
one integers(0,n,size=(10000,n)) call per breed. Use linear 2.5 and 97.5
percentiles. Only the single primary interval drives interpretation.

Lower bound above +0.002 supports a material gain for these fits. An upper
bound below +0.002 rules out a gain of this size under this analysis, not
equivalence. Otherwise size unresolved. Lower bound above zero supports a
directional advantage, upper below zero its reversal. Report fit-specific
signs regardless of pooling. Show leave-one-fit-out means for the original
and matched comparisons. With only three reused fits do not interpret
photo intervals or a three-sample t interval as new-training-run evidence.

Cross-check raw scores, case order and intervals independently before
reporting. This does not overturn or repeat the original prospective test.
No per-photo data released. No human preference, calibrated uncertainty,
runtime, biological or security conclusions.
