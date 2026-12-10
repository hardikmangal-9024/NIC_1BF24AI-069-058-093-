"""Harris Hawks Optimization (Heidari et al., Future Generation Computer Systems, 2019).

The implementation follows Algorithm 1 of the paper:

- |E| >= 1: exploration (perch on a random hawk, or perch relative to the
  rabbit and the mean hawk position).
- |E| < 1 and r >= 0.5: soft besiege if |E| >= 0.5, hard besiege if |E| < 0.5.
  These moves are always accepted.
- |E| < 1 and r < 0.5: soft or hard besiege with progressive rapid dives.
  The hawk adopts candidate Y or the Levy candidate Z only when that candidate
  is better than its current position.

A hawk generation is synchronous: every hawk reads the population, the mean
position, and the rabbit location from the start of the generation. The rabbit
is the best location found so far and is kept even if the hawk that discovered
it later moves away.

Escaping energy uses the fraction of the shared evaluation budget that has
been consumed, so PSO and HHO are compared at equal effort rather than at
equal iteration counts. HHO spends extra evaluations on Levy dives, and those
evaluations count toward the same budget.
"""

from __future__ import annotations

import math

import numpy as np


def _levy_sigma(beta: float) -> float:
    # sigma in the Mantegna Levy construction used by Heidari et al.
    numerator = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    denominator = math.gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0)
    return (numerator / denominator) ** (1.0 / beta)


def harris_hawks_optimization(
    objective,
    lb: float,
    ub: float,
    dim: int,
    n_pop: int,
    max_fes: int,
    rng: np.random.Generator,
    init_positions: np.ndarray,
    beta: float = 1.5,
    on_generation=None,
) -> dict:
    """Run HHO and return the best-so-far result."""
    if init_positions.shape != (n_pop, dim):
        raise ValueError("init_positions must have shape (n_pop, dim)")
    if max_fes < n_pop:
        raise ValueError("max_fes must be at least the population size")

    sigma = _levy_sigma(beta)
    X = init_positions.copy()
    fitness = np.empty(n_pop, dtype=float)
    for i in range(n_pop):
        fitness[i] = float(objective(X[i]))
    fes = n_pop

    best_idx = int(np.argmin(fitness))
    best_f = float(fitness[best_idx])
    best_x = X[best_idx].copy()
    history = [(fes, best_f)]
    iterations = 0
    if on_generation is not None:
        on_generation(fes, X.copy(), best_x.copy(), best_f)

    while fes < max_fes:
        # E1 decreases from 2 toward 0 as the budget is spent. E0 in [-1, 1]
        # makes the rabbit's escaping energy E = E1 * E0 fall in [-E1, E1].
        progress = fes / max_fes
        E1 = 2.0 * (1.0 - progress)
        X_old = X.copy()
        f_old = fitness.copy()
        X_mean = X_old.mean(axis=0)
        rabbit = best_x.copy()
        iterations += 1

        for i in range(n_pop):
            if fes >= max_fes:
                break

            E0 = 2.0 * rng.random() - 1.0
            E = E1 * E0

            if abs(E) >= 1.0:
                # Exploration. q >= 0.5: perch based on a random other hawk.
                # q < 0.5: perch in a region between the rabbit and the flock mean.
                q = rng.random()
                if q >= 0.5:
                    rand_idx = int(rng.integers(0, n_pop))
                    X_rand = X_old[rand_idx]
                    r1 = rng.random()
                    r2 = rng.random()
                    candidate = X_rand - r1 * np.abs(X_rand - 2.0 * r2 * X_old[i])
                else:
                    r3 = rng.random()
                    r4 = rng.random()
                    candidate = (rabbit - X_mean) - r3 * (lb + r4 * (ub - lb))
                candidate = np.clip(candidate, lb, ub)
                cand_f = float(objective(candidate))
                fes += 1
                X[i] = candidate
                fitness[i] = cand_f
                if cand_f < best_f:
                    best_f = cand_f
                    best_x = candidate.copy()
            else:
                # Exploitation. r >= 0.5 means the rabbit fails to escape
                # (besiege). r < 0.5 means a successful zigzag escape, so the
                # hawks add progressive rapid dives.
                r = rng.random()
                jump = 2.0 * (1.0 - rng.random())  # J, random jump strength of the rabbit

                if r >= 0.5 and abs(E) >= 0.5:
                    # Soft besiege.
                    candidate = (rabbit - X_old[i]) - E * np.abs(jump * rabbit - X_old[i])
                    candidate = np.clip(candidate, lb, ub)
                    cand_f = float(objective(candidate))
                    fes += 1
                    X[i] = candidate
                    fitness[i] = cand_f
                    if cand_f < best_f:
                        best_f = cand_f
                        best_x = candidate.copy()
                elif r >= 0.5 and abs(E) < 0.5:
                    # Hard besiege.
                    candidate = rabbit - E * np.abs(rabbit - X_old[i])
                    candidate = np.clip(candidate, lb, ub)
                    cand_f = float(objective(candidate))
                    fes += 1
                    X[i] = candidate
                    fitness[i] = cand_f
                    if cand_f < best_f:
                        best_f = cand_f
                        best_x = candidate.copy()
                else:
                    # Progressive rapid dives. Build Y, then Z = Y + random * Levy.
                    if abs(E) >= 0.5:
                        # Soft besiege with dives: surprise pounce around the rabbit.
                        Y = rabbit - E * np.abs(jump * rabbit - X_old[i])
                    else:
                        # Hard besiege with dives: hawks shrink the distance to
                        # the flock mean as the rabbit tires.
                        Y = rabbit - E * np.abs(jump * rabbit - X_mean)
                    Y = np.clip(Y, lb, ub)
                    fY = float(objective(Y))
                    fes += 1

                    fZ = None
                    Z = None
                    if fes < max_fes:
                        u = rng.normal(0.0, sigma, size=dim)
                        v = rng.normal(0.0, 1.0, size=dim)
                        levy = 0.01 * u / (np.abs(v) ** (1.0 / beta))
                        step = rng.random(dim) * levy
                        Z = np.clip(Y + step, lb, ub)
                        fZ = float(objective(Z))
                        fes += 1

                    current_f = float(f_old[i])
                    # Paper rule: move to Y if it improves, otherwise try Z.
                    # If both improve, keep the better one.
                    adopted = False
                    if fZ is None:
                        if fY < current_f:
                            X[i] = Y
                            fitness[i] = fY
                            adopted_f = fY
                            adopted_x = Y
                            adopted = True
                    elif fY <= fZ and fY < current_f:
                        X[i] = Y
                        fitness[i] = fY
                        adopted_f = fY
                        adopted_x = Y
                        adopted = True
                    elif fZ < current_f:
                        X[i] = Z
                        fitness[i] = fZ
                        adopted_f = fZ
                        adopted_x = Z
                        adopted = True

                    if adopted and adopted_f < best_f:
                        best_f = adopted_f
                        best_x = adopted_x.copy()

            history.append((fes, best_f))

        if on_generation is not None:
            on_generation(fes, X.copy(), best_x.copy(), best_f)

    return {
        "best_fitness": best_f,
        "best_position": best_x,
        "history": history,
        "evaluations": fes,
        "iterations": iterations,
    }
