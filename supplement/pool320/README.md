# Full-pool experiment · Appendix A.1 and Table A.4

[Sessions](sessions.csv.gz) · [Rounds](rounds.csv.gz) · [Final regret](../../results/tables/table_a4.csv) · [Paired tests](../../results/tables/table_a4_tests.csv)

Table A.4 compares CoFEI with Binary access on the same 30 tasks, two
learners (πBO-Pair and Crowd-BT) and four source conditions. In the main
experiment the learner ranks a fresh sample of 30 candidates at each step.
In the full-pool experiment it ranks all 320 candidates at every step.
Both policies receive six initial comparisons and 18 adaptive comparisons.

Appendix A.1 counts a further 480 **Native challenger** controls in this
archive. These runs use the same feedback protocol and all 320 candidates
without external scores. A control depends only on the learner, task and
interaction seed. The archive stores it once per combination of those three
fields, across two learners, 30 tasks and eight interaction seeds.

## Reproduce the table

Run these commands from the repository root. The [statistical script](../../analysis/table_a4.py)
uses only the Python standard library. The first command compares the results
with the published CSVs. The second writes copies to a new location.

```sh
python -B analysis/table_a4.py
python -B analysis/table_a4.py --output outputs/table_a4
```

Use `--model PI` or `--model CB` with `--output` to examine one learner at a
time. Each exploratory result has its own set of 15 tests.

## Match the two pools

The [main session archive](../../results/raw/) supplies the 30-candidate
records. Select `Duel` in M2 and M6 for CoFEI and `DuelOpen` in M3 and M6
for Binary access. The full-pool records here use the paper's policy names.
For each policy, match on task, model, source condition, level, source
seed and interaction seed. Cross seeds within each of the two
[batches](../../docs/data.md#sampling-and-feedback). The analysis checks
the initial comparisons, initial incumbent and feedback stream across
successful runs. A fixed feedback stream allows different observations
when policies choose different pairs.

| Source condition | Full-pool sessions | Completed | Four-way matches |
| --- | ---: | ---: | ---: |
| High | 5,760 | 5,758 | 2,878 |
| Weak | 5,760 | 5,758 | 2,875 |
| Mismatch | 1,920 | 1,919 | 958 |
| Harmful | 1,920 | 1,920 | 958 |
| Table A.4 subtotal | 15,360 | 15,355 | 7,669 |
| Native challenger, source-free | 480 | 480 | — |
| Full-pool archive | 15,840 | 15,835 | — |

Of 7,680 planned designs, 7,669 completed both policies at both pool sizes.
The [Figure 6 extracts](../README.md#figure-6) include the same mismatch
sessions. Do not add them to the totals.

For `arm=Native challenger`, `env` is the string `None`, `source_seed` is
empty and `level` is 0.0. The support and opposition counts stay at zero
and the width stays at one. If the learner's first candidate is the
incumbent, the next eligible candidate challenges it. The winner stays.
These controls are independent of the four source conditions and are
excluded from the two-policy comparisons in Table A.4.

## Read the records

Both gzip files contain UTF-8 CSV. Join them on `id` within this archive.
Candidate IDs range from 0 to 319 within each task.

| Fields | Meaning |
| --- | --- |
| `batch`, `task`, `model`, `env`, `level`, `source_seed`, `seed`, `arm`, `pool` | Experimental design, policy and candidate count |
| `initial`, `initial_rec`, `feedback_hash` | Six ordered triples of candidate IDs and labels, starting incumbent and digest of the feedback uniforms |
| `status`, `error_kind` | The five failed GP fits retain their design and exception type. They have no scores or round rows. |
| `final_id`, `final_regret`, `AIP`, `BQR` | Final recommendation and regret, average interaction-pair regret, and lowest regret among all queried candidates |
| `comparison`, `S`, `F`, `k` | Comparison 7–24 and the counts of agreement and disagreement before it, with the authorized width |
| `nominee`, `native_rank`, `collision`, `incumbent`, `challenger` | Proposed candidate, its one-based rank, whether it equals the incumbent, and the actual contestants |
| `left`, `right`, `label`, `winner` | The ordered pair and outcome. A label of +1 selects the left candidate and −1 selects the right candidate. |
| Round `regret`, `AIP`, `BQR` | Regret of the new incumbent, lower regret in this pair, and best queried regret to date |

## Read the tests

The analysis averages over interaction seeds, source seeds, levels, conditions
for the overall average, tasks and learners, in that order. Means and sample
standard deviations use 15 equally weighted task families. The script retains
exact midrank fractions through aggregation and enumerates all 32,768 signs
of the paired family differences for each two-sided test.

Each condition and the overall average contribute three contrasts.
`Binary-CoFEI_30` and `Binary-CoFEI_320` subtract CoFEI final regret from
Binary access final regret. Positive values favor CoFEI.
`gap_320_minus_30` subtracts the first gap from the second.
`p_raw` and `p_holm` give the raw and adjusted probabilities for one
family of 15 tests.

## Verify trajectories and refit

With the [analysis dependencies](../../analysis/requirements.txt),
`python -B tools/verify_pool320.py` checks all 285,030 recorded adaptive
comparisons against the task data, source scores and simulated feedback.
It checks eligibility using the recorded ranks. To reconstruct the rankings
and the exact fallback challenger, install the [model dependencies](../../reproduction/requirements.txt)
and run `python -B reproduction/replay320.py sample`. To refit all 480
source-free controls, run `python -B reproduction/replay320.py run --arm Native`. See the
[replay guide](../../docs/models.md#full-pool-replay) for full and selective runs.
