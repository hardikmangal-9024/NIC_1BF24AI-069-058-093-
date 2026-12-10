# Comparative Analysis of Particle Swarm Optimization and Harris Hawks Optimization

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

D = 30 for every function. The optimum value of every benchmark used here is 0, so a smaller final fitness is a better result. A result near 0 means the algorithm reached the neighborhood of the known minimum. A large result means it stalled on a local minimum or never reached the valley.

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
| Population | 30 | Number of particles |
| c1 | 2 | Weight on the personal best |
| c2 | 2 | Weight on the global best |
| w | 0.9 down to 0.4 | Decreasing inertia (Shi and Eberhart, 1998) |
| Vmax | 0.2 · (ub − lb) | Stops a particle from jumping across the whole box in one step |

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

The Lévy step uses Mantegna's formula with β = 1.5, the constant from the HHO paper:

Levy = 0.01 · u / |v|^(1/β), u ~ Normal(0, σ²), v ~ Normal(0, 1)

HHO has no cognitive or social coefficients to tune. Population size and the Lévy constant are the only controls, and β is fixed by the paper.

### 4.3 Fairness note on evaluations

A PSO generation evaluates each particle once. An HHO dive evaluates up to two extra candidates (Y and Z). If the comparison were "500 iterations each", HHO would quietly receive more evaluations. This study stops both algorithms at **15000 function evaluations**. Dive evaluations are part of that budget, so HHO completes fewer generations. That is the correct trade: the dive is powerful only if the extra guess is worth more than one ordinary PSO move.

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

| Function | Formula | Search range | Optimum | Landscape |
| --- | --- | --- | --- | --- |
| Sphere | `sum_i x_i^2` | [-100, 100]<sup>D</sup> | 0 | unimodal |
| Rosenbrock | `sum_i [100 (x_{i+1} - x_i^2)^2 + (x_i - 1)^2]` | [-30, 30]<sup>D</sup> | 0 | unimodal |
| Rastrigin | `10 D + sum_i [x_i^2 - 10 cos(2 pi x_i)]` | [-5.12, 5.12]<sup>D</sup> | 0 | multimodal |
| Ackley | `-20 exp(-0.2 sqrt(mean x^2)) - exp(mean cos(2 pi x)) + 20 + e` | [-32, 32]<sup>D</sup> | 0 | multimodal |
| Griewank | `sum_i x_i^2 / 4000 - prod_i cos(x_i / sqrt(i)) + 1` | [-600, 600]<sup>D</sup> | 0 | multimodal |
| Schwefel | `418.9829 D - sum_i x_i sin(sqrt(|x_i|))` | [-500, 500]<sup>D</sup> | 0 | multimodal |

### 6.2 Protocol

| Setting | Value |
| --- | --- |
| Dimension D | 30 |
| Population | 30 |
| Maximum function evaluations | 15000 |
| Independent runs per function | 30 |
| Master seed | 42 |
| Initial population | Shared inside each paired run |
| Boundary handling | HHO: clip to the box. PSO: clip and reverse the velocity component that hit the wall |
| What is recorded | Best-so-far fitness against evaluations |

Run k uses seed 42 + k to draw one initial population. PSO and HHO both start from that population. Their later random numbers come from separate generators, so the pairing is fair and the test below is a paired test. Every number in this report comes from `python simulate.py` with these settings.

### 6.3 What is compared

For each algorithm, each function, and each run, the recorded value is the best fitness found within the budget. Across 30 runs the report gives:

- best, worst, median, mean, and sample standard deviation
- the mean best-so-far curve, plus the interquartile band
- mean wall-clock time of this Python implementation

The statistical test is the **two-sided Wilcoxon signed-rank test** on the 30 paired final fitness values (Derrac et al., 2011). A result is called significant when p < 0.05. Because six functions are tested, a Bonferroni threshold of 0.0083 is also reported as a stricter check. It is not required to call a single function, and it is reported so a borderline p-value is not over-read.

### 6.4 Decision rule

This rule was fixed before looking at the tables.

1. On one function, the winner is the algorithm with the lower mean final fitness, but only if the Wilcoxon p-value is below 0.05. Otherwise the function is a tie.
2. The overall winner is the algorithm with more such wins.
3. If the win counts match, the lower average rank of the mean fitness breaks the tie. Rank 1 is the better mean on that function. Equal means share rank 1.5.

## 7. Results

### 7.1 Final accuracy

Lower is better. The bold mean is a statistically significant winner. A mean that is smaller but not bold did not pass the test.

| Function | PSO mean ± std | HHO mean ± std | p-value | Result |
| --- | --- | --- | --- | --- |
| Sphere | 6.989e-01 ± 6.730e-01 | **1.314e-64 ± 3.627e-64** | 1.86e-09 | HHO better |
| Rosenbrock | 2.805e+02 ± 3.371e+02 | **2.945e-02 ± 3.016e-02** | 1.86e-09 | HHO better |
| Rastrigin | 5.338e+01 ± 1.473e+01 | **4.134e-65 ± 1.587e-64** | 1.86e-09 | HHO better |
| Ackley | 9.791e-01 ± 6.475e-01 | **4.441e-16 ± 0.000e+00** | 1.86e-09 | HHO better |
| Griewank | 5.728e-01 ± 2.378e-01 | **0.000e+00 ± 0.000e+00** | 1.86e-09 | HHO better |
| Schwefel | 4.170e+03 ± 5.622e+02 | **8.704e+00 ± 4.347e+01** | 1.86e-09 | HHO better |

Average rank of the mean fitness (1 is better): **PSO 2.00**, **HHO 1.00**.

Best, median, and worst run:

| Function | PSO best | PSO median | PSO worst | HHO best | HHO median | HHO worst |
| --- | --- | --- | --- | --- | --- | --- |
| Sphere | 2.303e-02 | 5.023e-01 | 2.602e+00 | 8.142e-84 | 2.700e-68 | 1.315e-63 |
| Rosenbrock | 6.981e+01 | 2.055e+02 | 1.829e+03 | 7.948e-05 | 2.449e-02 | 1.338e-01 |
| Rastrigin | 2.101e+01 | 5.221e+01 | 8.570e+01 | 1.521e-79 | 4.978e-73 | 8.273e-64 |
| Ackley | 8.432e-02 | 1.069e+00 | 2.254e+00 | 4.441e-16 | 4.441e-16 | 4.441e-16 |
| Griewank | 1.291e-01 | 5.419e-01 | 9.824e-01 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| Schwefel | 3.032e+03 | 4.270e+03 | 5.099e+03 | 4.147e-04 | 2.958e-01 | 2.388e+02 |

### 7.2 Statistical result

Significant wins at α = 0.05: **PSO 0**, **HHO 6**, ties 0.

Every significant result also passes the Bonferroni threshold of 0.0083. The overall call does not depend on leaving the six tests uncorrected. The p-value is the same on every function because one algorithm was better in all 30 paired runs. For a two-sided Wilcoxon signed-rank test, 30 differences of the same sign give the smallest p-value the test can return, 2/2^30 = 1.86e-09.

### 7.3 Convergence

The curves below are the mean best-so-far fitness over 30 runs. The shaded band is the interquartile range across runs. The vertical axis is logarithmic. A recorded fitness of 0 is drawn at 1e-18 so the logarithm is defined. Every table uses the raw value.

![Mean convergence curves of PSO and HHO](results/convergence.png)

Mean best-so-far fitness at four points in the budget:

| Function | Algorithm | 25% of budget | 50% of budget | 75% of budget | 100% of budget |
| --- | --- | --- | --- | --- | --- |
| Sphere | PSO | 2.671e+03 | 7.103e+02 | 5.563e+01 | 6.989e-01 |
| Sphere | HHO | 6.178e-08 | 1.817e-17 | 3.900e-62 | 1.314e-64 |
| Rosenbrock | PSO | 6.190e+05 | 7.612e+04 | 3.580e+03 | 2.805e+02 |
| Rosenbrock | HHO | 7.557e-02 | 3.124e-02 | 2.976e-02 | 2.945e-02 |
| Rastrigin | PSO | 2.310e+02 | 1.658e+02 | 8.087e+01 | 5.338e+01 |
| Rastrigin | HHO | 1.213e-07 | 1.143e-19 | 2.410e-63 | 4.134e-65 |
| Ackley | PSO | 1.104e+01 | 7.094e+00 | 3.308e+00 | 9.791e-01 |
| Ackley | HHO | 5.243e-05 | 4.948e-10 | 4.441e-16 | 4.441e-16 |
| Griewank | PSO | 2.504e+01 | 7.393e+00 | 1.501e+00 | 5.728e-01 |
| Griewank | HHO | 4.012e-08 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| Schwefel | PSO | 8.222e+03 | 6.162e+03 | 4.579e+03 | 4.170e+03 |
| Schwefel | HHO | 3.003e+01 | 8.835e+00 | 8.764e+00 | 8.704e+00 |

At 25% of the budget, HHO has the better mean curve on **6** of 6 functions and PSO on **0**. At the full budget, HHO has the better mean on **6** of 6 and PSO on **0**.

### 7.4 Distribution of the runs

Each box is log10 of the final best fitness over the 30 runs. A lower box is better. A short box means the runs agreed with each other. A recorded fitness of 0 is drawn at 1e-18.

![Box plots of final fitness](results/boxplots.png)

### 7.5 Runtime

Both algorithms stop at the same number of evaluations. The clock times below are for this Python code. HHO updates hawks one at a time and sometimes builds a Lévy candidate, so a higher clock time does not by itself mean a worse search. The quality comparison in Sections 7.1 to 7.3 is the one that answers the AAT.

![Runtime comparison](results/runtime.png)

| Function | PSO mean runtime (s) | HHO mean runtime (s) | PSO generations | HHO generations |
| --- | --- | --- | --- | --- |
| Sphere | 0.072 | 0.198 | 499.0 | 352.8 |
| Rosenbrock | 0.141 | 0.268 | 499.0 | 352.8 |
| Rastrigin | 0.129 | 0.250 | 499.0 | 352.8 |
| Ackley | 0.162 | 0.286 | 499.0 | 352.8 |
| Griewank | 0.156 | 0.280 | 499.0 | 352.8 |
| Schwefel | 0.108 | 0.235 | 499.0 | 352.8 |

## 8. Discussion

**HHO performs better on this study.** It has 6 statistically significant wins out of 6 functions (two-sided Wilcoxon signed-rank test, α = 0.05). The other algorithm has no significant win, and every function shows a significant difference.

On the 2 unimodal functions, HHO is significantly better on 2 and PSO on 0. HHO's significant unimodal results are Sphere, Rosenbrock.

On the 4 multimodal functions, HHO is significantly better on 4 and PSO on 0. HHO's significant multimodal results are Rastrigin, Ackley, Griewank, Schwefel.

### 8.1 Function-by-function reading

1. **Sphere** (unimodal). Unimodal, separable. A smooth bowl. Tests convergence speed. HHO is about 64 orders of magnitude lower on the mean (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Sphere.

2. **Rosenbrock** (unimodal). Unimodal, non-separable. A narrow curved valley. Tests whether the search can follow a ridge. HHO is about 4 orders of magnitude lower on the mean (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Rosenbrock.

3. **Rastrigin** (multimodal). Multimodal, separable. Many regularly spaced local minima. HHO is about 66 orders of magnitude lower on the mean (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Rastrigin.

4. **Ackley** (multimodal). Multimodal. An almost flat outer region with a steep hole at the origin. HHO is about 15 orders of magnitude lower on the mean (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Ackley.

5. **Griewank** (multimodal). Multimodal, non-separable. Local optima from the cosine product, with a global bowl. HHO is at a recorded mean of 0, which is this objective's numerical floor once a point is close enough to the minimizer (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Griewank.

6. **Schwefel** (multimodal). Multimodal and deceptive. The global minimum sits near the corner of the search space, far from the next-best local minima. HHO is about 479 times lower on the mean (0 PSO run wins, 30 HHO run wins, 0 ties). The paired Wilcoxon test is significant (p = 1.86e-09). HHO is the better algorithm on Schwefel.

### 8.2 How the mechanisms show up in the curves

PSO spends every evaluation on a move it has to accept. It remembers `pbest`, so one bad step does not erase a good discovery, but every particle is pulled toward `gbest`. That pull finishes a search only when `gbest` is already in the right valley. HHO can reject a dive, so some evaluations do not move a hawk. Under the shared budget this is visible in the generation counts: PSO averages about 499 generations and HHO about 353.

On these six functions the extra dive cost was repaid. HHO leads at 25% of the budget on 6 functions and still leads at the end on 6, so the gap is a faster descent, not a lucky final sample. The hard-besiege step moves a hawk toward the rabbit. Once that rabbit is inside a bowl, the swarm collapses onto it. PSO's velocity is clamped at 20% of the box width, so near the end it is still taking long steps while the remaining distance is small. Sphere, Ackley, and Griewank show this: HHO is already at the numerical neighborhood of the origin while PSO is still descending.

6 of the 6 functions have a stronger pattern than the means: HHO's worst run is better than PSO's best run. A single unlucky HHO run still beats a single lucky PSO run on those functions. Schwefel is the case to look at in the box plot, because HHO's spread is wide there. The orange box is long, and the mean is pulled up by the weak runs, but the weak HHO runs are still far below the PSO cluster.

### 8.3 What this does and does not prove

The No Free Lunch theorem says that, averaged over all possible objective functions, no search algorithm wins. A winner on these six functions is a statement about **this** set: smooth bowls, a valley, and the usual multimodal tests at D = 30. It is the comparison the AAT asks for. It is not a claim that the same algorithm would win on every engineering problem.

Other limits of the study:

- PSO was run at standard coefficients, not coefficients tuned function by function. A tuned PSO could close some gaps. HHO was also left at the paper's default β, so the same restraint was applied to both.
- Dimension, population, and budget were fixed. A much larger budget would shrink the gap on easy functions, because both methods would have time to finish.
- Only box-constrained single-objective problems were used. There are no constraints, no noise, and no discrete variables.
- HHO places an out-of-box coordinate on the boundary, as in the original paper. PSO does the same and also reverses that velocity component. The two boundary rules are the usual ones for each algorithm; they are not identical.
- Runtime favors the simpler PSO loop in Python. It should not be used as the performance verdict.

## 9. Conclusion

On the protocol in Section 6, **HHO** is the algorithm supported by the simulation.

The evidence is the mean final fitness over 30 paired runs, confirmed with the Wilcoxon signed-rank test at α = 0.05. HHO has 6 significant wins, PSO has 0, and 0 functions are ties. Average ranks are PSO 2.00 and HHO 1.00.

The practical recommendation, for a problem that looks like these benchmarks, is to prefer **HHO** when the evaluation budget is limited to 15000 calls and the parameters will not be tuned. Every function in the table has a significant winner.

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
