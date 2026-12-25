# CoFEI experimental records

## Reproduce the reported results

Run the commands from the repository root. The first command uses the Python standard library. The statistical analysis uses [NumPy, pandas and SciPy](../analysis/requirements.txt) and reads the frozen inputs in [reproduction](../reproduction/). It runs offline without fitting any models.

```sh
python -B analysis/reproduce.py --check
python -B analysis/reproduce.py
python -B tests/test_results.py
```

The second command recalculates all 19 CSV files in [tables](../results/tables/) and [figures](../results/figures/), including Fig. 6 and Table A.4. It compares each cell with the archived result in a temporary directory, allowing relative error up to 1e-12 or absolute error up to 1e-14 for floating-point values. To keep new files or reconstruct the two historical CSV archives, choose unused output directories.

```sh
python -B analysis/reproduce.py --output outputs/rebuilt
python -B analysis/reproduce.py --extract outputs/restored
```

## What the records contain

The [five raw shards](../results/raw/) are independently readable gzip-compressed CSV files with the same header and UTF-8 byte order mark. Together they hold 186,840 physical sessions, including 186,768 completed sessions and 72 failed attempts retained for coverage accounting. See the [module and condition counts](../reproduction/coverage.json). The 93,960-row ablation archive is a subset of these records. The extractor preserves the original CSV bytes and order, including rows outside the paper's two-model ablation. The [manifest](../results/raw/manifest.json) gives SHA-256 checksums for the shards and both decompressed CSV streams. Gzip headers and compression can differ on reconstruction.

| Module | Physical rows | Analysis |
|---|---:|---|
| M1 | 49,680 | Cross-architecture benchmark with 23 learners |
| M2 | 29,520 | Four external-information methods and the first ablation batch's shared controls |
| M3 | 52,200 | Additional first-batch ablations |
| M4 | 12,960 | Random and changing guidance |
| M5 | 7,200 | Three engineering cases |
| M6 | 35,280 | Second ablation batch |

The [full-pool supplement](../supplement/pool320/) adds 15,840 sessions.
The 15,360 CoFEI and Binary access runs supply the 320-candidate columns
of Table A.4. The 480 Native challenger controls each use one of two learners,
30 tasks and eight interaction seeds. All 480 completed. The 30-candidate
counterparts already appear in M2, M3 and M6. This gives 202,603 completed
runs out of 202,680 overall, counting the Figure 6 extracts only once.

The ablation subset includes M2 arms `A`, `Native`, `Duel` and all M3 and M6 rows. To read a subset directly, use the streaming reader.

```python
from analysis.reproduce import rows

for row in rows("ablation_sessions.csv.gz"):
    if row["status"] == "COMPLETE" and row["model"] in ("PI", "CB"):
        print(row["task"], row["arm"], row["final_regret"])
        break
```

### Identifiers

The [arm mapping](../results/arm_mapping.csv) distinguishes stored policy IDs, static controls and alternatives derived from the same trajectory. In particular, **the paper's Native setting is B**. The archived ID `Native` identifies the *Native challenger* ablation. The model IDs `PI`, `API`, `SL` and `CB` denote πBO-Pair, α-πBO-Pair, SplitLBI and Crowd-BT. The [learner registry](../results/tables/table2.csv) maps all 23 M1 IDs to names, families and acquisition implementations.

| Raw arm | Manuscript label | Meaning |
|---|---|---|
| A | A, Target-only | Learner without external guidance |
| B | B, Native | Learner with its own external-information method |
| Duel | C, CoFEI-only | CoFEI acting on the target-only learner |
| DuelD | D, Native + CoFEI | CoFEI acting on the native fusion method |
| Native, NativeD | Native challenger, with or without native fusion | First legal native challenger and the returning incumbent |
| DuelFixed, DuelAll, DuelOpen | Fixed authority, Unrestricted access, Binary access | Three access policies |
| RP, SP, SO | Random pairs, Source-only queries, Source-only (no feedback) | SO comes from [static.json](../reproduction/static.json) |
| E1, E2, E3 | Direct fusion, Evidence-weighted fusion, Beta-LCB reliability gate | Alternative fusion rules |
| E6, E7 | Fixed source opponent, Fixed native opponent | Alternative opponent rules |
| DuelFit, NativeFit | CoFEI or Native, learner output | Same history evaluated using the learner's final recommendation |

### Session fields

The reader returns strings. Parse `initial`, `k` and `rounds` with `json.loads` when populated. Candidate indices start at zero. Native ranks start at one.

| Fields | Definition |
|---|---|
| module, task_family, task, model, arm | Study, family, task or case, learner/method ID and policy ID |
| env, level, source_seed, seed | Guidance condition, perturbation level, source replication and interaction seed. Source-independent rows use an empty source seed. |
| status, error_kind, attempts, elapsed | Completion indicator, failure category if applicable, attempt count and elapsed seconds |
| key, A_key, Native_key, NativeD_key | Session identifier and available references to corresponding controls |
| adapter_arm, n, domain | Learner adapter, candidate universe size and recommendation domain |
| initial, initial_rec | Six initial triples [first candidate, second candidate, label] and the fitted initial recommendation. A positive label favors the first candidate. |
| rounds, k | Aligned arrays for 18 active comparisons and the permitted prefix sizes |
| final_id, final_regret, learner_final_id, learner_final_regret | Returned recommendation and regret, then the fitted learner's alternative on the same history |
| AIP, BQR | Mean regret of the better member of each active pair and best regret over all queried candidates, respectively. BQR includes initialization. |
| real_fits, hypothetical_fits, unique_candidates | Fit counts and number of distinct queried candidates |
| return_rounds, outside_rounds, collision_rounds, blocked_rounds | Counts of returning-incumbent rounds, incumbents outside the pool, nominations equal to the incumbent and blocked nominations |
| authorized_rounds, positive_authority_rounds, mean_k, max_k | Counts with k greater than one or positive authority, mean and largest prefix size |
| target_hash, feature_hash, feedback_hash | Fingerprints of the evaluation utilities, features and feedback stream or seed scheme |

Within `rounds`, `S` and `F` count past agreements and contradictions, and `gamma` records authority before the query. `x` and `native_rank` describe the proposal before substitution. `incumbent`, `challenger`, `outside`, `collision` and `blocked_proposal` describe the contest when applicable. `action` and `label` give the observed comparison. `rec`, `learner_rec`, `regret` and `learner_regret` track recommendations and their losses. Round-level `AIP` is the single pair's regret and `BQR` is the running minimum.

## Statistical outputs

| Result | Data and unit of analysis |
|---|---|
| [Table 2](../results/tables/table2.csv) and [Fig. 2](../results/figures/figure2.csv) | M1 compares Target-only, Native challenger and CoFEI across 15 task families. The [learner statistics](../results/tables/learner_results.csv) and [paired tests](../results/tables/learner_tests.csv) retain the original A versus C comparisons, with 92 contrasts per metric. |
| [Table 3](../results/tables/table3.csv) and [Fig. 3](../results/figures/figure3.csv) | Four methods under four guidance conditions. Fig. 3 reports each family's matched D minus B effect. |
| [Table 4](../results/tables/table4.csv) and [ablation tests](../results/tables/ablation_tests.csv) | Equal weights for πBO-Pair and Crowd-BT. Source-independent controls are expanded over matched designs. Early-only variants use the first batch. Tests compare CoFEI to 14 controls across the four conditions and their average, giving 70 contrasts per metric. SO has no comparisons. |
| [Appendix A.3](../results/tables/appendix_a3.csv) and [Fig. 4](../results/figures/figure4.csv) | Authority after 0 through 24 observations, reconstructed from source scores and observed comparisons. Adaptive rounds 1–9 and 10–18 use observations 6–14 and 15–23. The sign switches after observation 15 for ForwardReverse and ReverseForward. Random permutes one score vector per task and source seed. The field closed_10_18 reports the fraction with k equal to one throughout the last nine rounds. |
| [Fig. 5](../results/figures/figure5.csv) | Native proposal ranks on designs completed by all four fusion rules. |
| [Fig. 6](../results/figures/figure6.csv) | [Full-pool replay](../supplement/figure6.py) for 958 designs matched across both policies and both pool sizes. Positive cumulative regret reduction indicates an improvement on repeated nominations. |
| [Table A.4](../results/tables/table_a4.csv) and [tests](../results/tables/table_a4_tests.csv) | Final regret on 7,669 four-way matches. Each condition and the average contribute three contrasts to a single Holm correction. Positive Binary access minus CoFEI differences favor CoFEI. |
| [Fig. 7](../results/figures/figure7.csv) | Utility gaps, better-candidate choice probabilities and fractions below 0.60 on designs shared by all three policies. |
| [Table 5](../results/tables/table5.csv) and [Fig. 8](../results/figures/figure8.csv) | [Continuous-utility rescoring](../results/tables/engineering_sessions.csv) of the archived M5 actions and recommendations. The raw M5 outcomes use ranks. Fig. 8 averages the four methods within each jointly completed seed and reports the standard error over seeds. |

In Figure 2, `arm` takes the values `A`, `Native` and `C` (raw M1 codes
`A`, `Native` and `Duel`). The 24 plotted rows cover two metrics and four
conditions. Six rows marked `Average` give equal-weight summaries across
conditions. The `valid` field counts completed sessions underlying each row.
Both source-free series reuse their respective 2,760 sessions across the four
conditions. CoFEI uses 44,154 completed sessions across those conditions.
The [Figure 2 replay](models.md#figure-2-replay) checks a fixed sample.

For benchmark summaries, average from the innermost stratum outward over interaction seeds, source seeds, levels, conditions when pooled, tasks and learners when pooled. The final mean and sample SD use the 15 family values. Engineering summaries use completed seeds. A cell can therefore have a different valid count from its paired comparison.

The [Tables 3 and 5 tests](../results/tables/paired_tests.csv) match C with A and D with B on completed designs. The two GP-based methods share A and C, so their C minus A comparison enters the correction once. Negative differences favor the left arm. Each metric uses a separate Holm correction over 28 contrasts for Table 3 and 21 for Table 5. Benchmark tests enumerate all 32,768 family sign assignments. Engineering tests sample 99,999 assignments with seed 20261217 and add one to both the tail count and draw count. All tests are two-sided. One and two stars denote adjusted p-values below 0.05 and 0.01, respectively.
