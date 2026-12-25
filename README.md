# CoFEI

**A general framework for contestable fusion of external information in pairwise preference optimization**

Guangli Yang, Shan Ren, Jin Wang, Haoliang Shi and Chuang Wang

CoFEI lets an external source nominate a challenger from the top of a preference
learner's ranking. Agreement with observed comparisons adjusts the number of
eligible candidates. A direct comparison with the incumbent decides which
candidate carries forward. The learner keeps its own update rule.

[Data and seeds](docs/data.md) · [Models](docs/models.md) · [Result files](docs/results.md) · [Citation](CITATION.cff)

## Find a result

| Manuscript | Data | What to check |
| --- | --- | --- |
| Table 2 and Figure 2 | [23 learners](results/tables/table2.csv), [three plotted series](results/figures/figure2.csv), [learner metrics](results/tables/learner_results.csv), [tests](results/tables/learner_tests.csv) | Target-only, Native challenger and CoFEI across four source conditions |
| Table 3 and Figure 3 | [Four methods](results/tables/table3.csv), [paired tests](results/tables/paired_tests.csv) | CoFEI-only vs Target-only and Native + CoFEI vs Native |
| Table 4 and Figures 4–7 | [Ablations](results/tables/table4.csv), [paired tests](results/tables/ablation_tests.csv) | πBO-Pair and Crowd-BT, with matched designs for each comparison |
| Table 5 and Figure 8 | [Engineering results](results/tables/table5.csv), [seed-level scores](results/tables/engineering_sessions.csv), [paired tests](results/tables/paired_tests.csv) | COF Xe/Kr, 3D printing and HOPV15, evaluated on continuous targets |
| Appendix A | [Tasks](docs/tasks.csv), [changing guidance](results/tables/appendix_a3.csv) | Source construction, seed batches and switching after comparison 15 |
| Table A.4 | [Full-pool sessions and rounds](supplement/pool320/), [final regret](results/tables/table_a4.csv), [paired tests](results/tables/table_a4_tests.csv) | CoFEI and Binary access with 30 or 320 candidates per round |
| Appendix B.3 | [Numerical calculation](supplement/rbf_bounds.py) | RBF preference GP example and the conditional terminal bounds |

[Figure data](results/figures) are available as CSV. [Session records](results/raw)
are split into five independently readable gzip CSV files. They contain 186,840
interactive sessions, including 72 unsuccessful runs. The ablation subset can
be reconstructed from the same records. The [320-candidate archive](supplement/pool320/)
adds 15,840 sessions. Across both archives, 202,603 of 202,680 runs completed.
The Figure 6 files repeat the mismatch subset for convenience.

| Archive | Attempted | Completed |
| --- | ---: | ---: |
| Main studies, including the Figure 2 controls | 186,840 | 186,768 |
| Full pool, CoFEI and Binary access | 15,360 | 15,355 |
| Full pool, Native challenger | 480 | 480 |

## Quick start

Run the commands from the repository root. These checks use only
the Python standard library.

```bash
git clone https://github.com/yglYGL111/CoFEI.git
cd CoFEI
python -B verify.py
python -B analysis/reproduce.py --check
python -B analysis/table_a4.py
```

### Recompute the reported results

Use Python 3.12 or 3.13 in a fresh virtual environment. These commands use a POSIX shell.
On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python -B analysis/reproduce.py
```

The last command rebuilds the statistics and figure data in a temporary
directory and compares them with the published CSV files. To keep a new copy,
use `python -B analysis/reproduce.py --output outputs/results`.

### Read the three series in Figure 2

[Figure 2](results/figures/figure2.csv) contains 24 bars and six additional
averages. Each bar reports the mean and sample standard deviation over 15
task families after averaging the 23 learners within each family.

| Figure label | M1 policy code (`arm`) | Query and recommendation |
| --- | --- | --- |
| Target-only | `A` | Use the learner's pair and return its fitted recommendation. |
| Native challenger | `Native` | Challenge the incumbent with the first eligible candidate in the learner's ranking and keep the winner. |
| CoFEI | `Duel` (CLI `C`) | Allow an external nomination within the authorized region and keep the winner. |

The two controls each use 2,760 sessions from the main archive. They use no
source scores, so their values repeat across conditions. All Figure 2 runs
use 30 candidates per adaptive round. The 480 additional controls use
the full library and are counted separately in Appendix A.1.

### Compare pool sizes in Table A.4

The [Table A.4 script](analysis/table_a4.py) matches both policies at both
pool sizes. It verifies the 20 estimates and 15 Holm-adjusted tests using
7,669 complete designs across 15 task families. For separate estimates by
learner, write new CSV files to an unused directory.

```bash
python -B analysis/table_a4.py --model PI --output outputs/by_learner
python -B analysis/table_a4.py --model CB --output outputs/by_learner
```

With the analysis dependencies installed, run `python -B tools/verify_pool320.py`
to check the initial comparisons, feedback, access rules and outcomes of all
285,030 recorded active comparisons. The [full-pool guide](supplement/pool320/)
describes the matching keys, failures and test directions.

### Check the protocol

```bash
python -B tools/source_alignment.py
python -B tools/verify_trajectories.py
python -B supplement/figure6.py
python -B supplement/rbf_bounds.py
```

These checks use the frozen inputs and saved comparisons. The trajectory
audit reconstructs support and opposition, proposal width, feedback and
winner retention on 67,894 completed CoFEI sessions. It also checks both
Figure 2 controls, covering all 49,674 completed M1 sessions including
the CoFEI runs already counted above. The numerical appendix script
computes constants from the design and feedback rule alone.

### Refit the models

The six main modules used Linux x86-64 and Python 3.12. Install the
[model dependencies](reproduction/requirements.txt) in a fresh environment
for all learners. The following example refits one Crowd-BT session and checks
its choices against the recorded trajectory.

```bash
python -m pip install -r reproduction/requirements.txt
python -B reproduction/replay.py check
python -B reproduction/replay.py static
python -B reproduction/replay.py run --module M2 --model CB --arm C --limit 1
python -B reproduction/replay.py models
python -B reproduction/replay.py figure2
python -B reproduction/replay320.py sample
python -B reproduction/replay320.py run --arm Native
```

The `models` check refits one example per learner and comparison method.
Each session fits a learner after the six initial comparisons and after
each of 18 adaptive comparisons. The [model guide](docs/models.md) gives
the learner IDs, replay options and platform considerations. The software
and frozen inputs reproduce the fitted models for individual sessions.

The `figure2` check refits 138 examples covering all three series and 23
learners. The [320-candidate replay](reproduction/replay320.py) regenerates
comparisons from the original seeds. Its sample covers both learners, both
source-guided policies in all four conditions, and the source-free controls.
Use `run --arm Native` to refit the 480 full-pool controls, or
`python -B reproduction/replay320.py run` for all 15,840 full-pool records.
See [replay options](docs/models.md#full-pool-replay).

## Reading the identifiers

| Setting | Meaning | External information enters through |
| --- | --- | --- |
| A | Target-only | No external channel |
| B | Native | The method's own fusion rule |
| C | CoFEI-only | The CoFEI nomination rule |
| D | Native + CoFEI | Both channels |

The method IDs are `PI` (πBO-Pair), `API` (α-πBO-Pair), `SL` (SplitLBI) and
`CB` (Crowd-BT). The GP methods share the same learner in A and C. An
identical GP comparison is counted once in each multiple-testing family.
The [archive mapping](results/arm_mapping.csv) connects original session keys
to the names used in the paper. In particular, the archived `Native` arm
is the *native challenger* ablation. Use setting B for the native fusion baseline.

## Citation and reuse

Please cite the [manuscript and authors](CITATION.cff) and record the Git
commit used for your analysis. The authors' software is distributed under
the [MIT license](LICENSE). See the [data sources](docs/data.md#source-attribution)
and [third-party notices](THIRD_PARTY_NOTICES.md) for upstream materials.
