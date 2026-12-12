# Does the warning comparison depend on absolute error?

Retrospective sensitivity on the same saved DTD and Pet cases as the
[original ranking test](selective-risk-protocol.md). No changes to
ranking, retention or the original outcome. Is the edge-rule advantage
specific to absolute RGB error? Compare the two edge warnings (seam and
visible only) with the two flow warnings (dispersion and mean RMS distance
to the direct point) at 80% retention on each cohort, C32/C34/C35 rules
and data unchanged.

For each photo and mask compute the visible 4-pixel frame around the hole:
the 56x56 square minus the central 48x48, with corners included. For each
RGB channel subtract the frame's own channel mean, take the root mean of
all squared centered values across frame pixels and channels, floor the
result at 1 RGB8 level. Divide the direct patch RMS by that denominator
before averaging retained risks. This changes the loss, not the selection
or model. Report how many frames used the floor. Neither a perceptual
score nor a pure texture control: it upweights smooth frames and can
penalize a rule correlated with its denominator.

Use C32's stratified paired photo bootstrap with seed 3917 for DTD, 3919
for Pet, 10,000 replicates. Recompute each retained set on every sample;
fit order 11,29,47; average masks and fits equally. Primary family: both
flow scores minus both edge scores in order (dispersion-seam,
dispersion-visible, distance-seam, distance-visible), both datasets, so
8 contrasts. Linear 0.3125 and 99.6875 percentiles (Bonferroni).
Positive intervals favor the edge score, negative favor flow, else
unresolved. Claim all four advantages survive both datasets only if all
lower bounds exceed zero. A reversal limits the earlier finding to its
metric. There is no cross-unit engineering margin for this diagnostic.

As a separately labeled secondary family, complete the missing absolute
error comparison dispersion minus visible-only on the two datasets.
Report linear 1.25 and 98.75 percentiles from the same resamples.
Report all means, descriptive fit results and verify reconstruction of
the four C32/C35 absolute risks. No new warnings or retention sweep.
Local CPU only, 20 minutes and 100 MiB persistent per implementation.
Fixtures and separate original-archive reconstruction before use.
