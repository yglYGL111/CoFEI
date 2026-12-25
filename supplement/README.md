# Supplementary checks

## Appendix A.1 and Table A.4

The [full-pool archive](pool320/) contains all four source conditions for
πBO-Pair and Crowd-BT, plus 480 source-independent Native challenger sessions.
Run `python -B analysis/table_a4.py` from the repository
root to reproduce the comparison with the original 30-candidate sessions.
The two Figure 6 files below are overlapping extracts for Mismatch only.

## Figure 6

[Session data](mismatch_sessions.csv.gz) and [round data](mismatch_rounds.csv.gz)
join on `id`, which is local to this experiment. The records cover 960 source
mismatch designs for πBO-Pair and Crowd-BT, each run with two policies
(CoFEI and Binary access) and two active pool sizes (30 and 320).
Both policies draw on the same 320-candidate task library. Three unsuccessful
sessions affect two designs, leaving 958 complete sets of four runs.

The session table contains the task, method, seed pair, policy, pool size,
initial comparisons and recommendation, status and outcomes. In the round
table, `comparison` runs from 7 to 24. `S` and `F` are the pre-query counts of
agreement and disagreement. `nominee` and `native_rank` describe the proposal
before substitution. `incumbent` and `challenger` are the actual contestants.
A label of +1 favors `left` and −1 favors `right`.

A direct nomination requires positive authority and no collision with the
incumbent. A repeat is a direct nomination of a candidate that was already
directly nominated in the same session. Each repeat contributes one to
the count and the winner's utility minus the incumbent's previous utility
to the reduction in regret. A negative contribution means the new winner
was worse. Only repeat rounds contribute to the lower panels.

Run `python -B supplement/figure6.py` to check both series against
[the plotted values](../results/figures/figure6.csv). Add
`--out outputs/figure6.csv` for a separate copy.

## Appendix B.3

Run `python -B supplement/rbf_bounds.py` to reproduce the numerical
constants for the RBF preference GP with analytic EUBO. The calculation
uses 320 candidates, six initial comparisons, 18 active rounds, a
30-candidate active pool and Bradley–Terry scale 8. The script computes
the probability of missing the top ranks, minimizes over tied midranks
by dynamic programming and solves the terminal inequalities by bisection.

The baseline bound still contains the net forecast term. The tighter
terminal expressions depend on the forecast and terminal error assumptions
in Appendix B.3. The script evaluates their coefficients without estimating
those quantities from the data.
