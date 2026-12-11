# Reward design

This page explains what the three rewards measure, how they are computed, and
how a trainer should use them. The on-disk format of reward rows and closure
records is in [group rewards](data/rewards-groups.md); the code is in
`src/ldm_rl/reward/`.

## Setting

- **Snapshot.** The state of a search campaign before round *t*: measured
  history, the round's GP posterior (`private/gp.json`), the incumbent `I_t`
  (best measured utility so far), and the remaining evaluation budget.
- **Group.** *m* episodes run independently by the same policy from the same
  snapshot. Each episode ends by submitting a candidate list `C_{t,i}` (it may
  contain several candidates and repeats). Each submitted position goes through
  admission; only admitted positions count. Positions marked
  `already_measured` (or rejected for any other reason) never earn reward.
- **Utility scale.** All values are larger-is-better. For a case with
  `direction: minimize`, the objective is negated, so `I_t`, `incumbent`, `Y_t`
  and TTS `incumbent_before` are negative numbers when the metric is positive
  (for example, objective `0.8483` is utility `-0.8483`).
- **Group-relative by design.** Reward scales differ greatly between snapshots
  (`I_t`, GP output scale). Compare rewards only within a group. Every row
  carries `snapshot_id`, `group_id`, `incumbent` and `y_std` so the trainer can
  normalize.

## The three rewards

| Type | Question it answers | Needs | Available when |
| --- | --- | --- | --- |
| `qei_single` | How promising is this episode's own submission under the GP? | Snapshot GP | The episode's `record.json` is written |
| `qei_marginal` | How much expected improvement would the group lose without this episode? | Snapshot GP, whole group | All paths of the group are terminal |
| `measured_attribution` | How much real, measured improvement did this episode's submissions produce? | Group closure with real evaluations | All closure receipts are returned |

### 1. Single-path qEI (equations 5–6)

For episode *i*, take its distinct admitted candidates, draw `n_mc` joint
samples `f` from the snapshot GP posterior (joint covariance, not independent
marginals), and average the best positive improvement over the incumbent:

```
qEI(C) = E_f[ max( max_{x in C} f(x) - I_t , 0 ) ]
r_i    = qEI(C_{t,i})
```

Samples use fixed standard-normal base draws (`seed`, default 0; `n_mc`,
default 2048), so the same inputs reproduce the same value. Repeated candidates
inside one path do not increase qEI. An `ok` episode with no admitted candidate
scores 0.

This reward is dense and cheap: it needs no evaluation. It measures what the
GP believes, not what was measured.

### 2. Group marginal qEI (equation 7)

Pool the distinct admitted candidates of all non-infrastructure paths. Draw one
joint sample matrix over the whole pool, then for each path:

```
r_i = qEI(pool) - qEI(pool without candidates that only path i submitted)
```

Both terms reuse the **same** samples; otherwise the difference would be
dominated by Monte Carlo noise. A candidate also submitted by another path is
not removed, so duplicating another path's idea earns nothing. This rewards
contributions the rest of the group did not make.

Special cases: a group with one path gives the single-path value with status
`single_path_degenerate`; a path whose candidates are all covered by other
paths gets 0 with status `fully_covered`.

### 3. Measured attribution (equations 8–10)

1. **Closure.** The group's distinct admitted candidates form the pool `C_t`.
   The case selector (`bo.selector`, currently `ucb_topk` with `beta`,
   `pool_size`, `k`, `seed`) chooses up to `k` candidates `X_t`. They are
   evaluated for real in the scorer image; successful measurements form `Y_t`.
   Closure runs only if the snapshot's remaining budget is at least `k`
   (otherwise `insufficient_budget`). An evaluation whose outcome is unknown is
   not retried automatically; the closure stays unresolved until a person
   decides.
2. **Improvement.** For each measured candidate,
   `phi(x) = max(u(x) - I_t, 0)` (case `reward.utility:
   improvement_over_incumbent`, the only utility implemented).
3. **Attribution by position.** Let `n(x)` be the number of admitted positions
   holding `x` across the whole group, counting repeats within one path. Each
   position receives `phi(x) / n(x)`; an episode's reward is the sum over its
   positions:

```
r_i = sum_{positions j of path i, x_j in Y_t}  phi(x_j) / n(x_j)
```

4. **Conservation (equation 10).** For every complete closure the code checks
   `sum_i r_i == sum_{x in Y_t} phi(x)`. Policy-failure penalties are excluded.
   A failed check raises an error instead of writing rewards.

Example: path A submits `[x, x]`, path B submits `[x]`, and `x` measures
`phi = 3`. `x` occupies three positions, so A receives 2 and B receives 1; the
total is 3. In the same group both marginal qEI values are 0, because each
path's candidate is covered by the other.

A path with admitted candidates but none in `Y_t` receives 0 with status
`no_measurement`. This reward reflects real outcomes but is sparse: only
paths that submitted one of the `k` selected candidates, and only when that
candidate beats the incumbent, receive a non-zero value.

## Episode outcomes and statuses

| Episode outcome | Reward row | Value |
| --- | --- | --- |
| `ok` | Written | Formula value, with a status below |
| `policy_failure` (no submission within limits) | Written, status `episode_not_ok` | Configured `failure_reward` (default 0). The empty path still takes part in the group's marginal and attribution calculations |
| `infra_failure` (container, gateway, provider error, `throttled`) | **Not written** | The path is retried once by the scheduler; an all-infrastructure group is not rewarded |

| Status | Meaning | Value |
| --- | --- | --- |
| `ok` | Normal | Formula value |
| `single_path_degenerate` | Marginal qEI in a one-path group | Single-path value |
| `fully_covered` | Marginal qEI; all of this path's candidates appear in other paths | 0 |
| `no_measurement` | Attribution; none of this path's candidates were measured successfully | 0 |
| `episode_not_ok` | Policy failure | `failure_reward` |
| `gp_unavailable` | The snapshot has no usable GP | `null` |
| `pending` | Closure receipts not yet complete | `null` |

`null` is never a zero reward. Do not train on a group while any of its
selected reward types is `pending`; the pipeline's training stage checks that
every selected group has complete terminal reward rows before running the
training command.

## Using the rewards in training

- Compute advantages **within a group** keyed by `(run_id, snapshot_id, group_id)`.
  Separate sampling runs against the same snapshot can reuse the same
  `group_id` (for example the default `g0`), so grouping only by
  `(snapshot_id, group_id)` across merged reward files would combine
  independent runs into one group. Take `run_id` from the source reward file
  (`rewards/<run_id>.jsonl`) or the second path segment of `episode_id`
  (`episodes/<run_id>/<snapshot>/<group>/...`). Mixing groups mixes
  incomparable scales.
- qEI values can be very small in absolute terms. Normalize within the group,
  or divide by `y_std` (the snapshot GP's target scale) if a cross-group scale
  is needed.
- Exclude rows with `null` values; keep `episode_not_ok` rows (they are policy
  outcomes) unless the training recipe says otherwise.
- `episode_id` is the episode directory relative to the data root, so a reward
  row joins directly to `record.json`, `calls.jsonl` and the raw trajectory.
  For session-captured students, `rollout_id` equals the capture session id.
- Which reward type (or combination) to optimize, and how to normalize, is a
  training decision. The framework produces all three with their scale
  information.

## Choices that are configurable

| Choice | Where | Effect |
| --- | --- | --- |
| Group size `m` | CLI `--m` | Larger groups give better baselines for advantages and more pool diversity |
| `k`, selector | case `bo.selector` | Larger `k` measures more candidates per group, making attribution denser at higher evaluation cost |
| Failure reward | CLI `--failure-reward` (fixed per run) | Default 0 treats "no submission" like "no improvement"; a negative value penalizes not submitting |
| Utility `phi` | case `reward.utility` | Only `improvement_over_incumbent` is implemented; a new utility is added in `reward/measured.py` |
| `n_mc`, `seed` | CLI `--n-mc`, `--seed` | Monte Carlo precision and reproducibility of qEI |

## Observed behavior on the development case

On the d085 development case (19 snapshots, one group of 4 paths each), the
share of non-zero rewards was 92% for single-path qEI, 72% for marginal qEI and
14% for measured attribution; 53% of groups had all-zero attribution with
`k = 2`. Conservation held with zero difference in every group. Details are in
the [FLOW2 report](reports/flow2-report.md). These numbers describe one case
and will differ on production cases.
