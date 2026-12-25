# Data and experimental design

[Task index](tasks.csv) · [Models](models.md) · [Results](results.md) · [Repository](../README.md)

## Benchmark inputs

Each row of [tasks.csv](tasks.csv) identifies one task and its position `i` in the
[task bank](../reproduction/inputs/bench/data/task_bank.npz).
[Source vectors](../reproduction/inputs/bench/data/sources.zip) and
[tie groups](../reproduction/inputs/bench/data/canonical.zip) are separate
archives of NumPy arrays. Each task has 320 candidates, numbered 0–319 within that task. The
same identifiers connect features, source scores and comparison records.

| Array | Contents | Used by |
| --- | --- | --- |
| `X_i` | Candidate features, one row per candidate | Preference learner |
| `O_i` | Original objective to minimize | Evaluation |
| `U_i` | Target utility, `(rankdata(-O_i, method="average") - 1) / 319` | Feedback simulator and evaluation |
| `raw_score` | Source scores in `candidate_id` order, higher is preferred | Source-aware policies |
| `group_id`, `group_score`, `weak_rank` | Tie groups and ranks derived from source scores | Consistency checks |

The task index gives the number of distinct target utilities. In particular,
ties occur in the discrete and real-data tasks. The latter are four-dimensional
model configuration problems. The archive contains evaluations of configurations,
without individual-level training examples.

### External scores

A source vector is identified by task, source type, perturbation level and
source seed. Each task has eight vectors per seed. All methods read the same
frozen vectors. The reproducible starting point is the recorded candidate and
score arrays. New random source draws are unnecessary.

| Condition | Source type | Level | Construction |
| --- | --- | --- | --- |
| High alignment | `structural` | 0.1, 0.2, 0.3 | Small perturbations of the task |
| Weak alignment | `structural` | 0.7, 0.8, 0.9 | Large perturbations of the same kind |
| Mismatch | `mismatch` | 0 | Independent random features, pseudo-Boolean functions or NK landscapes |
| Harmful | `harmful` | 0.2 | Negate the corresponding structural vector, preserving ties |

Structural perturbations act on inputs for continuous functions and on
coefficients for engineering design equations. For discrete tasks they affect
knapsack weights, values and capacity, NK contributions or route costs. Real-data
sources combine a validation model with a random cosine term.

[Source alignment](../tools/source_alignment.py) reproduces Appendix A.1.
It computes Spearman correlations on all candidates using average ranks for
ties, averages levels and seeds within task and then weights the 15 families
equally. It uses the 480 first-batch vectors and checks each harmful vector.
Both batches together contain 960 vectors.

### Sampling and feedback

| Batch | Source seeds | Interaction seeds | Coverage |
| --- | --- | --- | --- |
| 1 | 100, 102 | 200, 202, 204, 206 | Main comparisons, ablations and changing guidance |
| 2 | 101, 103 | 208, 210, 212, 214 | Additional ablation replications |

Cross the seeds **within** each row. Random pairs, source-only controls and
the three alternative fusion rules use the first batch. Source-independent
runs are shared across matching source settings.

For each task and interaction seed, the generator first draws 18 independent
pools of 30 without replacement within each pool, then six initial pairs of
distinct candidates, then the feedback uniforms. During execution the six
initial comparisons come first. The simulator uses
$P(i\succ j)=1/(1+\exp(-8(u_i-u_j)))$ in a consistent candidate order.
Matched designs use the same draws. After query paths diverge, a common uniform
can produce different observed winners.

For the [full-pool experiment](../supplement/pool320/), the simulator generates the same
random draws in the same order. At each of the 18 adaptive comparisons,
the full-pool policy ranks all 320 candidates. The challenger and incumbent
still undergo a single comparison. Both seed batches enter the analysis.

The first incumbent is the learner's recommendation after initialization.
The source nominates from the authorized prefix of the learner ranking. If the
nominee is the incumbent or the pair is forbidden, CoFEI takes the first legal
native challenger. An incumbent may return from outside the current pool.
The observed winner becomes the next incumbent. The two CoFEI settings return
the last observed winner.

### Random and changing guidance

For the random control, a permutation of the level-0.2 vector is fixed per
task and source seed. In the two switching controls, the score vector is
negated after comparison 15, starting either aligned or reversed. Six initial
and nine active comparisons precede the switch. Evidence accumulated before
the switch is retained. Figure 4 traces authority **after** feedback. The
appendix table averages authority **before** each active query in rounds 1–9
and 10–18.

## Engineering inputs

Each session uses the full library for every active round. These are simulated
comparisons over fixed engineering datasets. Target quantities and oracle
probabilities belong to the simulator. The optimizer observes comparison outcomes.

| Case | Candidates | Interaction seeds | Source | Target |
| --- | ---: | --- | --- | --- |
| COF Xe/Kr | 608 | 5000–5099 | Henry-coefficient selectivity | GCMC selectivity |
| 3D printing | 300 | 6100–6199 | Ranking from two earlier campaigns | Preference emulator for the target campaign |
| HOPV15 | 343 | 5000–5099 | M06-2X predicted efficiency | Experimental power conversion efficiency |

The [engineering inputs](../reproduction/inputs/cases/data) contain 14 COF
features and 20 principal components of first-conformer SOAP descriptors for
HOPV15. Of 350 HOPV15 records, 343 have both measurements. The source is the
arithmetic mean of M06-2X predictions across available conformers.
For 3D printing, the source ranking comes from 600 earlier configurations.
The target emulator uses 282 strict preferences. Its 44,850 pair probabilities
are predictions for the 300 target configurations.

COF and HOPV15 use the normalized continuous targets for stochastic
Bradley–Terry feedback. Their `Xn` arrays are learner inputs. In 3D printing,
join the source ranking by `candidate_id`, use `history_index` for pair lookup
and respect the stored initial pairs. The same unordered pair cannot be
queried twice. HOPV15 allows recommendations from the entire library.

**Table 5 and Figure 8** use continuous min–max normalized targets. The
original M5 records retain midrank scores for replay. Use the rescored
engineering results for the paper, or the `paper_metrics` field from a replay.
Benchmark regret uses normalized midranks. AIP
averages the regret of the better member of each of the 18 active pairs.
Final regret evaluates the returned candidate. Best-query regret includes
both members of the six initial pairs and all subsequent queries.

### Source attribution

The engineering files are processed inputs for these experiments. For
upstream data, study context and applicable reuse terms, consult the original
publications and repositories.

- **COF Xe/Kr** — [Frozen input table from chem-MFBO](https://github.com/Atinary-technologies/chem-MFBO/blob/1c24c08c99df12fc598e43493b309631bef9d1a2/data/clean/cofs.csv),
  [Gantzler et al. (2023)](https://doi.org/10.1039/D3DD00117B) and the
  [upstream simulation study](https://github.com/SimonEnsemble/multi-fidelity-BO-of-COFs-for-Xe-Kr-seps).
- **3D printing** — [Deneault et al. (2025)](https://doi.org/10.1039/D4DD00320A)
  and the [printing study archive](https://osf.io/fqp96/).
- **HOPV15** — [Lopez et al. (2016)](https://doi.org/10.1038/sdata.2016.86),
  the [Harvard organic photovoltaic dataset](https://doi.org/10.6084/m9.figshare.1610063.v4)
  and [Fare et al. (2022)](https://doi.org/10.1038/s41524-022-00947-9).
