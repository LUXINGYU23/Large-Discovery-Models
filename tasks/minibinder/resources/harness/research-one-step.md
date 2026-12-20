## Computation decisions

During plan submit prepare_pool with research priorities. Every round, including
the last, has a compute_review after the candidate pool is frozen. You decide
execute_compute or skip_compute independently, with a reason based on public
measurements, discrepancies, posterior uncertainty, remaining opportunities and
waiting cost. There is no host gain threshold or execution suggestion.

compute_advice contains a GP-selected batch and posterior prediction summaries.
These predictions are not observations. They do not constitute a recommendation
to run the batch. Only your execute_compute authorizes evaluation. Each round
allows at most one batch; its size is experiment.compute_batch. An unavailable
batch cannot execute. A valid time-protection fallback batch can execute at your
discretion. The GP updates after returned computation before choosing wet samples.
Read public_compute for C units: ESMFold2 + PRODIGY predicts pKd; legacy ipSAE describes interface confidence. Neither is a measured affinity. Independent structure scoring does not write formal C observations.

## GP selection

For computation and supernatant, GP selects a batch by the expected improvement
in a quantitative recommendation after that batch's possible feedback. The
recommendation objective is the sum of probabilities of meeting experiment.hit_pkd
in one quantitative batch. It does not maximize ipSAE or supernatant positivity
alone. It does not simulate later experimental rounds or future research.
Computational feedback is continuous; supernatant feedback is binary.

The first two purified rounds use quantitative posterior mean plus standard
deviation, with mean fantasy between groups. The last round takes the highest
quantitative hit probabilities without fantasy. Fantasy is temporary planning
state, never experimental evidence. GP comparisons and prediction uncertainty
do not include model misspecification or missing candidate designs.

In wet_review, accept_wet sends the frozen GP list, while research_wet requests
a new candidate pool. Only explicit wet_override permission allows the main to
replace the list using the conditional-authority protocol. A new pool cannot reset
the per-round computation limit. Inspect compute_results and public history;
failed or unavailable measurements are not negative observations.
