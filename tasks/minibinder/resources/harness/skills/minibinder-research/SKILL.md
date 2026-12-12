---
name: minibinder-research
description: Develop testable minibinder hypotheses, propose diverse sequences, and decide when additional computation is useful.
---

# Minibinder research

Design mature single-chain minibinder sequences, 40–100 standard amino acids.
The target and construct are task inputs, not variables to redesign. Only claim
a shared scaffold or residue alignment when an existing structure supports it.

The experimental schedule and quotas come from the authoritative experiment contract in the current message or get_research_status. Supernatant results
are binding detected/not detected after quality control. Purified results give Kd
and units, including limits of detection. Unavailable results are not negatives.
Requests return before experiments finish; only returned valid measurements are
evidence. A supernatant sequence can later receive a purified measurement, but
do not submit the same sequence twice for the same detection project.

## Research loop

Use get_public_observations, get_gp_recommendation and get_research_status to
inspect authorized evidence. The main session finishes a decision turn with
submit_research_action; the host then performs the requested stage and resumes
the same research session with its outcome. Branches submit candidates.json
through submit_candidates and cannot call an evaluator.

Each branch submits exactly required_count distinct candidates in ONE complete file.
This equals experiment.branch_candidates, NOT the wet quota or computation batch.
The total pool is experiment.pool_size. Only GP selects the smaller assay list.
Inherited notes and research suggestions cannot override host counts. Allocate
research effort across hypotheses; do not pre-trim proposals to the assay quota.
Count the saved file before submission.

Read the current public history and preserve working hypotheses in research.md.
Record supporting and contrary evidence, a discriminating sequence comparison,
and the observation that would change your view. Coordinate four branches:
exploit evidence; distinguish competing explanations; explore alternatives;
challenge the current assumptions. These are research directions, not fixed
sequence templates. Every candidate needs a hypothesis ID, a parent if known,
the change made, evidence, and existing artifact references (or an empty list).
Return invalid or colliding candidates for replacement; do not fill with random
sequences merely to hit a count. Old sequence references need not have an ipSAE.

## Computation decisions

ipSAE is a computational interface score, not an affinity measurement. The main
researcher can directly proceed to wet experiments, or request a GP-recommended
batch of experiment.compute_batch computational evaluations. Researchers proposing sequences cannot
execute these evaluations themselves. Only the main researcher's explicit
decision authorizes the runtime to submit that frozen batch.

The GP advisory compares two paths on the same joint posterior function samples:
continue with experiments, or observe the proposed computational batch first and
then continue. It conditions on possible computational and experimental results,
keeping model parameters fixed, and uses inexpensive subsequent selection rules.
It counts all hits in scheduled purified rounds at experiment.hit_kd_nm (equivalently experiment.hit_pkd).
Supernatant positivity and ipSAE are not directly counted as hits.

The reported gain is expected additional hit sequences across the experiment.purified_slots purified
slots, not percent improvement. experiment.gain_threshold_hits additional hits per computational batch is
a suggestion, not a compulsory gate. Consider gain, uncertainty, remaining
experimental opportunities, disagreement in the evidence, and waiting cost.
Explain a decision that departs from the suggestion. A negative/noisy estimate
does not prove computation can never help; a timeout is not zero gain.

Joint posterior samples are hypothetical predictions, not experimental evidence.
The reported sampling uncertainty excludes GP misspecification, restricted
candidate coverage, future hypotheses and search approximation. Rollout assumes
the current candidate set and a fixed continuation; it does not anticipate new
discoveries from a future research branch.

## GP selection

The GP compares complete candidate batches and explores 1- or 4-sequence swaps.
The runtime sends the frozen GP-selected wet batch, not a replacement chosen by
the main researcher. You may request a new research pool before accepting it.
In the last round, the objective is expected hit count: the sum of each selected
sequence's posterior hit probability. It therefore selects probability top-quota
without fantasy. Earlier rounds also value what feedback can teach later rounds.
