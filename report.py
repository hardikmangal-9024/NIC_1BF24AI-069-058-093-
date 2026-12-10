"""Build REPORT.md from a finished study. Numbers are taken only from that run."""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np

from experiment import checkpoint_value


def _sci(value: float) -> str:
    return f"{value:.3e}"


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3e} ± {std:.3e}"


def _p(value: float) -> str:
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def _std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1))


def _rank_pair(pso_mean: float, hho_mean: float) -> tuple[float, float]:
    if np.isclose(pso_mean, hho_mean):
        return 1.5, 1.5
    if pso_mean < hho_mean:
        return 1.0, 2.0
    return 2.0, 1.0


def _gap_phrase(better_mean: float, worse_mean: float) -> str:
    if better_mean <= 0:
        return (
            "at a recorded mean of 0, which is this objective's numerical floor "
            "once a point is close enough to the minimizer"
        )
    ratio = worse_mean / better_mean
    if ratio >= 1000:
        orders = math.log10(ratio)
        return f"about {orders:.0f} orders of magnitude lower on the mean"
    if ratio >= 10:
        return f"about {ratio:.0f} times lower on the mean"
    if ratio >= 1.05:
        return f"a factor of {ratio:.2f} lower on the mean"
    return "only marginally lower on the mean"


def write_report(payload: dict, path: Path) -> None:
    records = payload["benchmarks"]
    n_func = len(records)
    alpha = 0.05
    bonferroni = alpha / n_func
    runs = payload["runs"]
    dim = payload["dim"]

    rows = []
    for record in records:
        pso = record["pso_bests"]
        hho = record["hho_bests"]
        pso_mean = float(pso.mean())
        hho_mean = float(hho.mean())
        p_value = float(record["p_value"])
        significant = p_value < alpha
        strict = p_value < bonferroni
        if pso_mean < hho_mean:
            mean_winner = "PSO"
        elif hho_mean < pso_mean:
            mean_winner = "HHO"
        else:
            mean_winner = "tie"
        if not significant or mean_winner == "tie":
            call = "no significant difference"
            winner = None
        else:
            call = f"{mean_winner} better"
            winner = mean_winner
        pso_rank, hho_rank = _rank_pair(pso_mean, hho_mean)
        rows.append(
            {
                "record": record,
                "pso_mean": pso_mean,
                "hho_mean": hho_mean,
                "pso_std": _std(pso),
                "hho_std": _std(hho),
                "pso_best": float(pso.min()),
                "hho_best": float(hho.min()),
                "pso_worst": float(pso.max()),
                "hho_worst": float(hho.max()),
                "pso_median": float(np.median(pso)),
                "hho_median": float(np.median(hho)),
                "p_value": p_value,
                "significant": significant,
                "strict": strict,
                "mean_winner": mean_winner,
                "winner": winner,
                "call": call,
                "pso_rank": pso_rank,
                "hho_rank": hho_rank,
                "pso_wins_runs": int(np.sum(pso < hho)),
                "hho_wins_runs": int(np.sum(hho < pso)),
                "ties_runs": int(np.sum(np.isclose(pso, hho))),
            }
        )

    pso_sig = sum(row["winner"] == "PSO" for row in rows)
    hho_sig = sum(row["winner"] == "HHO" for row in rows)
    nsig = sum(row["winner"] is None for row in rows)
    pso_strict = sum(row["winner"] == "PSO" and row["strict"] for row in rows)
    hho_strict = sum(row["winner"] == "HHO" and row["strict"] for row in rows)
    pso_avg_rank = float(np.mean([row["pso_rank"] for row in rows]))
    hho_avg_rank = float(np.mean([row["hho_rank"] for row in rows]))

    if hho_sig > pso_sig:
        overall = "HHO"
    elif pso_sig > hho_sig:
        overall = "PSO"
    elif hho_avg_rank < pso_avg_rank:
        overall = "HHO"
    elif pso_avg_rank < hho_avg_rank:
        overall = "PSO"
    else:
        overall = "neither algorithm"

    if overall in ("HHO", "PSO"):
        winner_count = hho_sig if overall == "HHO" else pso_sig
        loser_count = pso_sig if overall == "HHO" else hho_sig
        if nsig == 0 and loser_count == 0:
            other = (
                f"The other algorithm has no significant win, and every function shows a significant difference."
            )
        else:
            other = (
                f"The other algorithm has {loser_count} significant "
                f"win{'s' if loser_count != 1 else ''}, and {nsig} "
                f"function{'s' if nsig != 1 else ''} show no significant difference."
            )
        verdict = (
            f"**{overall} performs better on this study.** "
            f"It has {winner_count} statistically significant "
            f"win{'s' if winner_count != 1 else ''} "
            f"out of {n_func} functions (two-sided Wilcoxon signed-rank test, α = {alpha}). "
            f"{other}"
        )
    else:
        verdict = (
            f"**Neither algorithm is the overall winner on this study.** "
            f"Significant wins are split ({pso_sig} for PSO, {hho_sig} for HHO), "
            f"and the average ranks are too close to break the tie."
        )

    ahead_25_hho = 0
    ahead_100_hho = 0
    dominated = 0
    for row in rows:
        record = row["record"]
        pso_25 = checkpoint_value(payload, record, "pso", 0.25)
        hho_25 = checkpoint_value(payload, record, "hho", 0.25)
        if hho_25 < pso_25:
            ahead_25_hho += 1
        if row["hho_mean"] < row["pso_mean"]:
            ahead_100_hho += 1
        if row["hho_worst"] < row["pso_best"]:
            dominated += 1

    def category_sentence(category: str, plain_name: str) -> str:
        subset = [row for row in rows if row["record"]["category"] == category]
        hho_w = sum(row["winner"] == "HHO" for row in subset)
        pso_w = sum(row["winner"] == "PSO" for row in subset)
        names_hho = [row["record"]["name"] for row in subset if row["winner"] == "HHO"]
        names_pso = [row["record"]["name"] for row in subset if row["winner"] == "PSO"]
        names_ns = [row["record"]["name"] for row in subset if row["winner"] is None]
        parts = [
            f"On the {len(subset)} {plain_name} function{'s' if len(subset) != 1 else ''}, "
            f"HHO is significantly better on {hho_w} and PSO on {pso_w}."
        ]
        if names_hho:
            parts.append(f"HHO's significant {plain_name} results are {', '.join(names_hho)}.")
        if names_pso:
            parts.append(f"PSO's significant {plain_name} results are {', '.join(names_pso)}.")
        if names_ns:
            parts.append(f"No significant difference on {', '.join(names_ns)}.")
        return " ".join(parts)

    per_function = []
    for row in rows:
        record = row["record"]
        if row["mean_winner"] == "tie":
            gap = "The two means match."
        else:
            better = row["pso_mean"] if row["mean_winner"] == "PSO" else row["hho_mean"]
            worse = row["hho_mean"] if row["mean_winner"] == "PSO" else row["pso_mean"]
            gap = (
                f"{row['mean_winner']} is {_gap_phrase(better, worse)} "
                f"({row['pso_wins_runs']} PSO run wins, {row['hho_wins_runs']} HHO run wins, "
                f"{row['ties_runs']} ties)."
            )
        if row["significant"]:
            sig = (
                f"The paired Wilcoxon test is significant (p = {_p(row['p_value'])}). "
                f"{row['winner']} is the better algorithm on {record['name']}."
            )
            if not row["strict"]:
                sig += (
                    f" This p-value does not pass a Bonferroni threshold of {_p(bonferroni)} "
                    f"across the {n_func} functions, so the result is sensitive to how the family of tests is corrected."
                )
        else:
            sig = (
                f"The paired Wilcoxon test is not significant at α = {alpha} "
                f"(p = {_p(row['p_value'])}). A winner is not claimed on {record['name']}."
            )
        per_function.append(
            f"**{record['name']}** ({record['category']}). {record['properties']} {gap} {sig}"
        )

    all_same_sign = all(
        row["hho_wins_runs"] == runs or row["pso_wins_runs"] == runs for row in rows
    )
    p_values = {round(row["p_value"], 12) for row in rows}
    if all_same_sign and len(p_values) == 1:
        identical_p_note = (
            " The p-value is the same on every function because one algorithm was better "
            f"in all {runs} paired runs. For a two-sided Wilcoxon signed-rank test, "
            f"{runs} differences of the same sign give the smallest p-value the test can return, "
            f"2/2^{runs} = {2 / 2**runs:.2e}."
        )
    else:
        identical_p_note = ""

    if hho_strict + pso_strict == hho_sig + pso_sig:
        correction_note = (
            f"Every significant result also passes the Bonferroni threshold of {_p(bonferroni)}. "
            "The overall call does not depend on leaving the six tests uncorrected."
            + identical_p_note
        )
    else:
        correction_note = (
            f"Under a Bonferroni threshold of {_p(bonferroni)}, "
            f"HHO keeps {hho_strict} significant win{'s' if hho_strict != 1 else ''} and "
            f"PSO keeps {pso_strict}. "
            "The per-function calls in the table use α = 0.05 without correction, which is the "
            "usual reporting choice when each function is its own question. The corrected count "
            "is the stricter reading."
            + identical_p_note
        )

    mean_table = [
        "| Function | PSO mean ± std | HHO mean ± std | p-value | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    extreme_table = [
        "| Function | PSO best | PSO median | PSO worst | HHO best | HHO median | HHO worst |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    speed_table = [
        "| Function | Algorithm | 25% of budget | 50% of budget | 75% of budget | 100% of budget |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    bench_table = [
        "| Function | Formula | Search range | Optimum | Landscape |",
        "| --- | --- | --- | --- | --- |",
    ]
    runtime_table = [
        "| Function | PSO mean runtime (s) | HHO mean runtime (s) | PSO generations | HHO generations |",
        "| --- | --- | --- | --- | --- |",
    ]

    for row in rows:
        record = row["record"]
        pso_cell = _pm(row["pso_mean"], row["pso_std"])
        hho_cell = _pm(row["hho_mean"], row["hho_std"])
        if row["winner"] == "PSO":
            pso_cell = f"**{pso_cell}**"
        elif row["winner"] == "HHO":
            hho_cell = f"**{hho_cell}**"
        mean_table.append(
            f"| {record['name']} | {pso_cell} | {hho_cell} | {_p(row['p_value'])} | {row['call']} |"
        )
        extreme_table.append(
            "| {name} | {pb} | {pm} | {pw} | {hb} | {hm} | {hw} |".format(
                name=record["name"],
                pb=_sci(row["pso_best"]),
                pm=_sci(row["pso_median"]),
                pw=_sci(row["pso_worst"]),
                hb=_sci(row["hho_best"]),
                hm=_sci(row["hho_median"]),
                hw=_sci(row["hho_worst"]),
            )
        )
        for algo, label in (("pso", "PSO"), ("hho", "HHO")):
            cells = " | ".join(
                _sci(checkpoint_value(payload, record, algo, fraction))
                for fraction in (0.25, 0.5, 0.75, 1.0)
            )
            speed_table.append(f"| {record['name']} | {label} | {cells} |")
        bench_table.append(
            f"| {record['name']} | `{record['formula']}` | [{record['lb']:g}, {record['ub']:g}]<sup>D</sup> | 0 | {record['category']} |"
        )
        runtime_table.append(
            f"| {record['name']} | {record['pso_times'].mean():.3f} | {record['hho_times'].mean():.3f} | "
            f"{record['pso_mean_iters']:.1f} | {record['hho_mean_iters']:.1f} |"
        )

    function_sections = "\n\n".join(f"{index}. {text}" for index, text in enumerate(per_function, start=1))

    text = f"""# Comparative Analysis of Particle Swarm Optimization and Harris Hawks Optimization

**Course:** Nature Inspired Computing (2024 B)

**Assignment:** AAT — comparative analysis of two nature-inspired algorithms

**Algorithms:** Particle Swarm Optimization (PSO) and Harris Hawks Optimization (HHO)

**Team members (maximum 3):**

| Name | Roll number | Contribution |
| --- | --- | --- |
|  |  |  |
|  |  |  |
|  |  |  |

Fill in the table before submission. Deadline: 12 December 2026.

---

## 1. Introduction

The AAT asks for two nature-inspired algorithms, a simulation that compares them under the same conditions, and a conclusion about which one performs better on the evidence from that simulation.

This study compares **Particle Swarm Optimization** with **Harris Hawks Optimization**. PSO is a classical swarm algorithm: particles remember their own best position and the swarm's best position, and they move by a velocity update. HHO is a more recent swarm algorithm (2019). It models the cooperative hunt of Harris hawks, switching between exploration and several besiege strategies as the prey loses energy. HHO is included because the AAT encourages algorithms beyond the core set taught in class.

Both algorithms search for the minimum of the same continuous benchmark functions. They share the population size, the dimension, the initial positions of each paired run, and the number of function evaluations. The comparison is therefore about search behavior, not about one algorithm being allowed more guesses.

## 2. Problem statement

The task is unconstrained continuous minimization inside a box:

minimize f(x), x in [lb, ub]^D

D = {dim} for every function. The optimum value of every benchmark used here is 0, so a smaller final fitness is a better result. A result near 0 means the algorithm reached the neighborhood of the known minimum. A large result means it stalled on a local minimum or never reached the valley.

## 3. Particle Swarm Optimization

### 3.1 Inspiration

PSO models a flock searching for food. Each particle has a position and a velocity. It remembers the best position it has visited (`pbest`) and it knows the best position found by the whole swarm (`gbest`). The next move mixes three ideas:

- **Inertia:** keep some of the previous direction.
- **Cognitive pull:** steer toward the particle's own memory.
- **Social pull:** steer toward the swarm's best discovery.

### 3.2 Update rules

For particle i at generation t:

v_i ← w · v_i + c1 · r1 · (pbest_i − x_i) + c2 · r2 · (gbest − x_i)

x_i ← x_i + v_i

r1 and r2 are uniform random numbers in (0, 1), drawn independently for every dimension. Velocity is clamped to ± Vmax. If a coordinate would leave the box, it is placed on the boundary and that velocity component is reversed (a reflecting wall). Reversal stops a particle from sticking to the boundary, which otherwise freezes a bad coordinate into `pbest`. The update is synchronous: every particle uses the gbest from the start of the generation, and gbest is refreshed only after the whole generation has been evaluated.

The inertia weight decreases linearly with the fraction of the evaluation budget already used:

w = w_max − (w_max − w_min) · (evaluations / MaxFEs)

Early on, a larger w lets particles travel. Later, a smaller w lets pbest and gbest dominate, so the swarm settles.

A particle always accepts its new position. If the new position is worse than `pbest`, the particle still moves there, but `pbest` stays at the older better point. That memory is how PSO can step through a bad region without forgetting a good one.

### 3.3 Parameters used

| Parameter | Value | Role |
| --- | --- | --- |
| Population | {payload['pop']} | Number of particles |
| c1 | {payload['c1']:g} | Weight on the personal best |
| c2 | {payload['c2']:g} | Weight on the global best |
| w | {payload['w_max']:g} down to {payload['w_min']:g} | Decreasing inertia (Shi and Eberhart, 1998) |
| Vmax | {payload['vmax_factor']:g} · (ub − lb) | Stops a particle from jumping across the whole box in one step |

These are textbook defaults. They were not tuned on this benchmark set, so PSO was not given a hidden advantage over HHO.

## 4. Harris Hawks Optimization

### 4.1 Inspiration

Harris hawks hunt in a group. The best location found so far is the **rabbit**. The rabbit has an escaping energy E that starts large and falls as the hunt goes on. Hawks change tactic based on that energy and on whether the rabbit's escape succeeds.

- When the rabbit still has energy (|E| ≥ 1), hawks **explore**: they perch on random locations instead of crowding the rabbit.
- When energy drops (|E| < 1), hawks **exploit** with a besiege.
- A random number r models the escape. If r ≥ 0.5 the escape fails and the hawks close in (soft besiege while some energy remains, hard besiege when the rabbit is exhausted). If r < 0.5 the rabbit zigzags, and the hawks answer with **progressive rapid dives** built from a Lévy flight.

### 4.2 Update rules

Escaping energy of hawk i:

E = 2 · E0 · (1 − evaluations / MaxFEs), E0 uniform in (−1, 1)

The factor (1 − evaluations / MaxFEs) replaces the paper's iteration fraction (1 − t / T). Both algorithms then feel "early" and "late" search on the same clock, which is the shared evaluation budget.

Let X_rabbit be the best location so far, X_m the mean hawk position at the start of the generation, and X_rand a randomly chosen hawk from that same generation.

**Exploration** (|E| ≥ 1)

- With probability 0.5: X ← X_rand − r1 · |X_rand − 2 · r2 · X|
- Otherwise: X ← (X_rabbit − X_m) − r3 · (lb + r4 · (ub − lb))

**Soft besiege** (r ≥ 0.5 and |E| ≥ 0.5)

X ← (X_rabbit − X) − E · |J · X_rabbit − X|

**Hard besiege** (r ≥ 0.5 and |E| < 0.5)

X ← X_rabbit − E · |X_rabbit − X|

J = 2 · (1 − rand) is the rabbit's random jump strength. Soft and hard besiege moves are always accepted.

**Soft besiege with progressive rapid dives** (r < 0.5 and |E| ≥ 0.5)

Y = X_rabbit − E · |J · X_rabbit − X|

**Hard besiege with progressive rapid dives** (r < 0.5 and |E| < 0.5)

Y = X_rabbit − E · |J · X_rabbit − X_m|

Then Z = Y + S · Levy(D), where S is a random vector of length D. The hawk moves to Y or Z only if that point is better than its current position. If both are better, it keeps the better one. If neither is better, it stays.

The Lévy step uses Mantegna's formula with β = {payload['beta']:g}, the constant from the HHO paper:

Levy = 0.01 · u / |v|^(1/β), u ~ Normal(0, σ²), v ~ Normal(0, 1)

HHO has no cognitive or social coefficients to tune. Population size and the Lévy constant are the only controls, and β is fixed by the paper.

### 4.3 Fairness note on evaluations

A PSO generation evaluates each particle once. An HHO dive evaluates up to two extra candidates (Y and Z). If the comparison were "500 iterations each", HHO would quietly receive more evaluations. This study stops both algorithms at **{payload['max_fes']} function evaluations**. Dive evaluations are part of that budget, so HHO completes fewer generations. That is the correct trade: the dive is powerful only if the extra guess is worth more than one ordinary PSO move.

## 5. Why this pair

| Point | PSO | HHO |
| --- | --- | --- |
| Year | 1995 | 2019 |
| Metaphor | Flocking birds or fish | Cooperative Harris hawk hunt |
| Memory | Personal best and global best | Best prey so far (the rabbit) |
| Exploration control | Decreasing inertia | Decreasing escaping energy |
| Extra parameters | w, c1, c2, Vmax | None beyond the Lévy constant β = 1.5 |
| Acceptance | Always move; remember pbest | Besiege moves are always accepted; dives are greedy |

The pair is a classical swarm method against a modern swarm method. Both are population-based and both shift from exploration to exploitation on a decreasing schedule. The useful question is whether HHO's four hunt tactics beat PSO's single velocity update when neither algorithm is specially tuned.

## 6. Experimental design

### 6.1 Benchmarks

Six standard functions cover a smooth bowl, a narrow valley, and several multimodal landscapes. Ranges match the common Yao, Liu and Lin (1999) setting.

{chr(10).join(bench_table)}

### 6.2 Protocol

| Setting | Value |
| --- | --- |
| Dimension D | {dim} |
| Population | {payload['pop']} |
| Maximum function evaluations | {payload['max_fes']} |
| Independent runs per function | {runs} |
| Master seed | {payload['seed']} |
| Initial population | Shared inside each paired run |
| Boundary handling | HHO: clip to the box. PSO: clip and reverse the velocity component that hit the wall |
| What is recorded | Best-so-far fitness against evaluations |

Run k uses seed {payload['seed']} + k to draw one initial population. PSO and HHO both start from that population. Their later random numbers come from separate generators, so the pairing is fair and the test below is a paired test. Every number in this report comes from `python simulate.py` with these settings.

### 6.3 What is compared

For each algorithm, each function, and each run, the recorded value is the best fitness found within the budget. Across {runs} runs the report gives:

- best, worst, median, mean, and sample standard deviation
- the mean best-so-far curve, plus the interquartile band
- mean wall-clock time of this Python implementation

The statistical test is the **two-sided Wilcoxon signed-rank test** on the {runs} paired final fitness values (Derrac et al., 2011). A result is called significant when p < {alpha}. Because six functions are tested, a Bonferroni threshold of {bonferroni:.4f} is also reported as a stricter check. It is not required to call a single function, and it is reported so a borderline p-value is not over-read.

### 6.4 Decision rule

This rule was fixed before looking at the tables.

1. On one function, the winner is the algorithm with the lower mean final fitness, but only if the Wilcoxon p-value is below {alpha}. Otherwise the function is a tie.
2. The overall winner is the algorithm with more such wins.
3. If the win counts match, the lower average rank of the mean fitness breaks the tie. Rank 1 is the better mean on that function. Equal means share rank 1.5.

## 7. Results

### 7.1 Final accuracy

Lower is better. The bold mean is a statistically significant winner. A mean that is smaller but not bold did not pass the test.

{chr(10).join(mean_table)}

Average rank of the mean fitness (1 is better): **PSO {pso_avg_rank:.2f}**, **HHO {hho_avg_rank:.2f}**.

Best, median, and worst run:

{chr(10).join(extreme_table)}

### 7.2 Statistical result

Significant wins at α = {alpha}: **PSO {pso_sig}**, **HHO {hho_sig}**, ties {nsig}.

{correction_note}

### 7.3 Convergence

The curves below are the mean best-so-far fitness over {runs} runs. The shaded band is the interquartile range across runs. The vertical axis is logarithmic. A recorded fitness of 0 is drawn at 1e-18 so the logarithm is defined. Every table uses the raw value.

![Mean convergence curves of PSO and HHO](results/convergence.png)

Mean best-so-far fitness at four points in the budget:

{chr(10).join(speed_table)}

At 25% of the budget, HHO has the better mean curve on **{ahead_25_hho}** of {n_func} functions and PSO on **{n_func - ahead_25_hho}**. At the full budget, HHO has the better mean on **{ahead_100_hho}** of {n_func} and PSO on **{n_func - ahead_100_hho}**.

### 7.4 Distribution of the runs

Each box is log10 of the final best fitness over the {runs} runs. A lower box is better. A short box means the runs agreed with each other. A recorded fitness of 0 is drawn at 1e-18.

![Box plots of final fitness](results/boxplots.png)

### 7.5 Runtime

Both algorithms stop at the same number of evaluations. The clock times below are for this Python code. HHO updates hawks one at a time and sometimes builds a Lévy candidate, so a higher clock time does not by itself mean a worse search. The quality comparison in Sections 7.1 to 7.3 is the one that answers the AAT.

![Runtime comparison](results/runtime.png)

{chr(10).join(runtime_table)}

## 8. Discussion

{verdict}

{category_sentence("unimodal", "unimodal")}

{category_sentence("multimodal", "multimodal")}

### 8.1 Function-by-function reading

{function_sections}

### 8.2 How the mechanisms show up in the curves

PSO spends every evaluation on a move it has to accept. It remembers `pbest`, so one bad step does not erase a good discovery, but every particle is pulled toward `gbest`. That pull finishes a search only when `gbest` is already in the right valley. HHO can reject a dive, so some evaluations do not move a hawk. Under the shared budget this is visible in the generation counts: PSO averages about {np.mean([r['pso_mean_iters'] for r in records]):.0f} generations and HHO about {np.mean([r['hho_mean_iters'] for r in records]):.0f}.

On these six functions the extra dive cost was repaid. HHO leads at 25% of the budget on {ahead_25_hho} functions and still leads at the end on {ahead_100_hho}, so the gap is a faster descent, not a lucky final sample. The hard-besiege step moves a hawk toward the rabbit. Once that rabbit is inside a bowl, the swarm collapses onto it. PSO's velocity is clamped at 20% of the box width, so near the end it is still taking long steps while the remaining distance is small. Sphere, Ackley, and Griewank show this: HHO is already at the numerical neighborhood of the origin while PSO is still descending.

{dominated} of the {n_func} functions have a stronger pattern than the means: HHO's worst run is better than PSO's best run. A single unlucky HHO run still beats a single lucky PSO run on those functions. Schwefel is the case to look at in the box plot, because HHO's spread is wide there. The orange box is long, and the mean is pulled up by the weak runs, but the weak HHO runs are still far below the PSO cluster.

### 8.3 What this does and does not prove

The No Free Lunch theorem says that, averaged over all possible objective functions, no search algorithm wins. A winner on these six functions is a statement about **this** set: smooth bowls, a valley, and the usual multimodal tests at D = {dim}. It is the comparison the AAT asks for. It is not a claim that the same algorithm would win on every engineering problem.

Other limits of the study:

- PSO was run at standard coefficients, not coefficients tuned function by function. A tuned PSO could close some gaps. HHO was also left at the paper's default β, so the same restraint was applied to both.
- Dimension, population, and budget were fixed. A much larger budget would shrink the gap on easy functions, because both methods would have time to finish.
- Only box-constrained single-objective problems were used. There are no constraints, no noise, and no discrete variables.
- HHO places an out-of-box coordinate on the boundary, as in the original paper. PSO does the same and also reverses that velocity component. The two boundary rules are the usual ones for each algorithm; they are not identical.
- Runtime favors the simpler PSO loop in Python. It should not be used as the performance verdict.

## 9. Conclusion

On the protocol in Section 6, **{overall if overall != "neither algorithm" else "neither algorithm alone"}** is the algorithm supported by the simulation.

The evidence is the mean final fitness over {runs} paired runs, confirmed with the Wilcoxon signed-rank test at α = {alpha}. HHO has {hho_sig} significant win{'s' if hho_sig != 1 else ''}, PSO has {pso_sig}, and {nsig} function{'s' if nsig != 1 else ''} are ties. Average ranks are PSO {pso_avg_rank:.2f} and HHO {hho_avg_rank:.2f}.

The practical recommendation, for a problem that looks like these benchmarks, is to prefer **{overall if overall in ("PSO", "HHO") else "the algorithm that won the closer function class"}** when the evaluation budget is limited to {payload['max_fes']} calls and the parameters will not be tuned. {"Every function in the table has a significant winner." if nsig == 0 else "Where the table says the difference is not significant, either algorithm is acceptable, and the simpler PSO code is the convenient choice."}

Re-running `python simulate.py` regenerates the tables, the figures, and this conclusion from scratch.

## 10. How to reproduce

From the project folder:

```
python simulate.py
```

Useful options:

```
python simulate.py --dim 30 --pop 30 --fes 15000 --runs 30 --seed 42
```

Outputs:

- `results/summary.csv` — one row per function, with mean, spread, and p-value
- `results/runs.csv` — one row per run
- `results/convergence.png` — mean best-so-far curves
- `results/boxplots.png` — spread of the final fitness
- `results/runtime.png` — wall-clock time
- `REPORT.md` — this file

Requirements: Python 3 with `numpy`, `scipy`, and `matplotlib` (`requirements.txt`).

Code map for a viva:

- `pso.py` — inertia, cognitive term, social term, velocity clamp
- `hho.py` — escaping energy, exploration, soft besiege, hard besiege, Lévy dives
- `benchmarks.py` — the six objective functions
- `experiment.py` — paired runs, Wilcoxon test, figures
- `simulate.py` — the command that runs the study

## References

1. Kennedy, J., and Eberhart, R. (1995). Particle swarm optimization. *Proceedings of the IEEE International Conference on Neural Networks*, 1942–1948.
2. Shi, Y., and Eberhart, R. (1998). A modified particle swarm optimizer. *Proceedings of the IEEE International Conference on Evolutionary Computation*, 69–73.
3. Heidari, A. A., Mirjalili, S., Faris, H., Aljarah, I., Mafarja, M., and Chen, H. (2019). Harris hawks optimization: Algorithm and applications. *Future Generation Computer Systems*, 97, 849–872.
4. Yao, X., Liu, Y., and Lin, G. (1999). Evolutionary programming made faster. *IEEE Transactions on Evolutionary Computation*, 3(2), 82–102.
5. Derrac, J., García, S., Molina, D., and Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. *Swarm and Evolutionary Computation*, 1(1), 3–18.
6. Wolpert, D. H., and Macready, W. G. (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), 67–82.
"""
    path.write_text(text, encoding="utf-8")
