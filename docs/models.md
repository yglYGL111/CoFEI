# Models and session replay

[Data and design](data.md) · [Results](results.md) · [Repository](../README.md)

CoFEI chooses a comparison using the learner's current ranking, the available
source scores and the observed target comparisons. Each session fits a new
preference model after six initial comparisons, then refits after each of 18
active comparisons. The release therefore provides model constructors, fixed
inputs and session designs. There is no single trained checkpoint shared by
the experiments.

## Run a session

Run the following commands from the repository root. The first three use
only NumPy, SciPy and pandas. The small CPU test suite uses the same packages.

```bash
python -B reproduction/replay.py check
python -B reproduction/replay.py static
python -B reproduction/replay.py run --module M2 --model CB --arm C --limit 1
python -B -m unittest discover -s tests -p "test_models.py"
```

`check` verifies input checksums, the task and score banks, the interaction
streams and the identity, status and group counts of the six main modules.
`static` recomputes the 480 source-only decisions without fitting a model.
`run` reads the eight design fields of each selected session, regenerates
the experiment, and compares the output with the recorded trajectory.
Only the simulator evaluates the hidden target.

The [recorded dependency versions](../reproduction/requirements.txt) refer
to the Linux x86-64, Python 3.12 experiment environment. Full replay also
uses PyTorch, BoTorch, GPyTorch, scikit-learn, XGBoost and LightGBM.
Use a separate Python environment for the full set.

```bash
python -m pip install -r reproduction/requirements.txt
python -B reproduction/replay.py check --strict
python -B reproduction/replay.py run --module M1 --model B05 --arm C --limit 1
python -B reproduction/replay.py run --module M5 --task 3D --model CB --arm D --limit 1 --out printing.jsonl.gz
```

The script uses one numerical thread per worker. Set `--workers` to run
several independent sessions concurrently. An unfiltered `run` requests all
186,840 sessions. Use `--key` for one archived design, or combine `--module`,
`--model`, `--arm`, `--task`, `--env` and `--seed`. The `--out` file must be
new. Each JSON line contains the archival key, the refitted record, paper
metrics and a list of mismatches.

**Engineering evaluation.** Use `paper_metrics` for Table 5. It evaluates
the selected IDs on the continuous min–max normalized target for each case.
The nested `record` preserves the original midrank scale for trajectory
verification. These two evaluations use exactly the same comparisons and
recommendations. For benchmark tasks both fields use normalized midranks.

## Study and method identifiers

| Module | Design | Models |
| --- | --- | --- |
| M1 | Cross-learner study | 23 registered learners |
| M2 | Four-method comparison and shared controls | PI, API, SL, CB |
| M3 | First ablation batch, additional controls | PI, SL, CB |
| M4 | Random or switching guidance | PI, SL, CB |
| M5 | COF Xe/Kr, 3D printing and HOPV15 | PI, API, SL, CB |
| M6 | Second ablation batch | PI, SL, CB |

The archive includes auxiliary runs. The paper uses PI and CB for the
ablation and changing-guidance analyses. The [results guide](results.md)
describes the study-specific selections and matched comparisons.

### Cross-learner study

The [model registry](../reproduction/inputs/m1/MODEL_REGISTRY.csv) gives
the ID, paper name, family and acquisition interface of every learner in
Table 2. The [dispatcher](../reproduction/cofei/m1.py) verifies the registry
before constructing a model.

| IDs | Model output | Pair scoring |
| --- | --- | --- |
| B05, B06 | BoTorch PairwiseGP with RBF and Matérn-5/2 kernels | Native Analytic EUBO |
| B01–B04 | Gaussian utility moments | Moment approximation to EUBO |
| L01–L07, T01–T04, G01–G03, N01–N03 | Pairwise win probabilities | Borda scores and entropy-based uncertainty in the same moment approximation |

BayesLinear and RFF-Bayes use Gaussian regression on feature differences
with linear and fixed random Fourier features, respectively. B03 and B04
use logistic and probit fits with approximate posterior covariance.
L07 classifies feature differences and contributes pairwise probabilities.
The neural variants fit a scalar score with a pairwise logistic loss using a
single network, a three-network ensemble or Monte Carlo dropout.

See the [model implementations](../reproduction/inputs/m1/src/learners.py),
[GP kernels](../reproduction/inputs/m1/src/gp_crowd_native.py) and
[moment calculation](../reproduction/inputs/m1/src/acquisition.py).

### Comparison methods

| ID | Method | Native fusion rule |
| --- | --- | --- |
| PI | πBO-Pair | Reweight candidate expected improvement by a decaying power of the source prior |
| API | α-πBO-Pair | Rescale expected improvement using normalized prior scores |
| SL | SplitLBI | Fit shared and worker-specific coefficients using source and target comparisons |
| CB | Crowd-BT | Process source pseudo-comparisons and target observations as separate workers |

PI and API share a target-only PairwiseGP with a posterior-mean opponent.
Their source-free settings A and C therefore coincide in Table 3.
SL and CB use a score-nearest opponent in their native policies. The
[benchmark](../reproduction/cofei/bench.py) and
[engineering](../reproduction/cofei/engineering.py) adapters implement
these pairwise study variants.

| CLI arm | Setting | Fitting | Delivered recommendation |
| --- | --- | --- | --- |
| A | Target-only | Target comparisons | Learner output |
| B | Native | Native fusion | Learner output |
| C | CoFEI-only | Target comparisons | Final observed winner |
| D | Native + CoFEI | Native fusion | Final observed winner |

The [policy](../reproduction/cofei/policy.py) counts agreements and
contradictions using the scores available when each comparison occurred.
Ties contribute to neither count. The [session loop](../reproduction/cofei/session.py)
restricts the source nomination to the authorized prefix. If the nomination
equals the incumbent or repeats a forbidden comparison, CoFEI takes the
first legal native challenger. The winner returns in the next round.

Use `Fixed`, `Binary` and `Always` to select fixed authority, binary access
and unrestricted access. Other control codes follow the
[archive mapping](../results/arm_mapping.csv). The raw IDs are part of each
session's hash. Learner-output controls reuse the corresponding trajectory's
`learner_final_id` and require no additional model fitting.

## Figure 2 replay

[Figure 2](../results/figures/figure2.csv) uses module M1 with a fresh pool of
30 candidates per adaptive comparison. Generate the statistics from all
recorded M1 runs with `python -B analysis/reproduce.py`. To check the model
fits, use the full model environment and run the following from the repository root.

```bash
python -B reproduction/replay.py figure2
python -B reproduction/replay.py run --module M1 --arm Native --model B01 --limit 1
```

The first command refits 138 sessions. Each of the 23 learners starts on
Sphere-2 with interaction seed 200. Target-only and Native challenger each
run once. CoFEI runs under High (0.1), Weak (0.7), Mismatch (0.0) and
Harmful (0.2) with source seed 100. The second command selects one
Native challenger session. Omit `--model B01 --limit 1` to refit all 2,760
M1 Native challenger controls.

## Full-pool replay

[replay320.py](../reproduction/replay320.py) uses the [full-pool archive](../supplement/pool320/).
The simulator draws the original pools, initial pairs and feedback uniforms
in their original order. Each active comparison then uses the full library.
The model sees only the comparison history. All three policies update the current
incumbent with the observed winner.

```bash
python -B reproduction/replay320.py sample
python -B reproduction/replay320.py run --arm Native
python -B reproduction/replay320.py run --model CB --workers 3
python -B reproduction/replay320.py run --model PI --arm Binary --env Weak --limit 1
python -B reproduction/replay320.py run --id 15842 15843
```

`sample` refits 18 examples. Each learner contributes one session per
source condition for CoFEI and Binary access, plus one Native challenger
control. `run` accepts `--model` (PI or CB), `--arm` (CoFEI, Binary or Native),
`--task`, `--env`, `--source-seed`, `--seed`, and either a list of
`--id` values or a `--limit`. An unfiltered run visits all 15,840 sessions.
The 480 controls have `--env None` and no source seed.
The process reports differences and exits with a nonzero status on a mismatch.
Use the [analysis environment](../analysis/requirements.txt) for Crowd-BT and
the [model environment](../reproduction/requirements.txt) for πBO-Pair.

The full-pool Crowd-BT runs used Windows, Python 3.10.11, NumPy 2.2.6
and SciPy 1.15.3. The πBO-Pair runs used Linux, Python 3.12.3, NumPy 2.5.3,
SciPy 1.18.1, PyTorch 2.14.1 and BoTorch 0.18.1.

Crowd-BT updates its state after each comparison. The GP replay reuses fits
only for identical tasks, interaction seeds and ordered histories. It retries
a GP fitting failure once and checks the final status against the archive.
For complete runs, checks include the initial recommendation, all 18 actions,
access widths, nominee ranks, observed winners and final metrics.

## Verification scope

`python -B reproduction/replay.py models` refits the first successful
CoFEI-only session for each of the 23 cross-learner models and the first
Native + CoFEI session for each of the four comparison methods. This
27-session check requires the full set of model dependencies.

`python -B reproduction/replay.py sample` runs the first complete record in
each of 61 predefined groups across all six modules. It uses B01–B04,
L03, Crowd-BT and SplitLBI. Identity fields, actions, labels and
recommendations must agree exactly. The absolute tolerance for continuous
outputs is 10⁻¹². A mismatch returns a nonzero exit code.

All 61 sampled trajectories matched in a Windows check using Python 3.13
and the package versions in `reproduction/requirements.txt`. This check
refits a sample of the 186,840 sessions.

Platform and solver versions can affect fitted trajectories. In a second
environment with NumPy 2.2.6 and SciPy 1.15.3, 59 of 61 sampled trajectories
matched in full. Two SplitLBI sessions differed during optimization
(Levy-20, C, seed 206 and Hartmann-6, A, seed 202). Both returned the
archived final candidate. The same differences occurred with the original
experiment code. The published summaries use the archived sessions.
