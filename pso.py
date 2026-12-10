"""Particle Swarm Optimization (Kennedy and Eberhart, 1995).

This is the synchronous global-best PSO with the linearly decreasing
inertia weight of Shi and Eberhart (1998). Every particle is updated from
the same gbest, then pbest and gbest are refreshed after the generation.

Minimization. The search stops at a fixed function-evaluation budget so the
comparison with Harris Hawks Optimization is on equal effort.
"""

from __future__ import annotations

import numpy as np


def particle_swarm_optimization(
    objective,
    lb: float,
    ub: float,
    dim: int,
    n_pop: int,
    max_fes: int,
    rng: np.random.Generator,
    init_positions: np.ndarray,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 2.0,
    c2: float = 2.0,
    vmax_factor: float = 0.2,
    on_generation=None,
) -> dict:
    """Run PSO and return the best-so-far result.

    Parameters
    ----------
    objective:
        Function of a 1-D numpy vector. Smaller is better.
    init_positions:
        Array of shape (n_pop, dim). Both algorithms in a paired run share it.
    vmax_factor:
        Velocity is clamped to ± vmax_factor * (ub - lb).
    """
    if init_positions.shape != (n_pop, dim):
        raise ValueError("init_positions must have shape (n_pop, dim)")
    if max_fes < n_pop:
        raise ValueError("max_fes must be at least the population size")

    span = ub - lb
    vmax = vmax_factor * span

    X = init_positions.copy()
    V = rng.uniform(-vmax, vmax, size=(n_pop, dim))
    fitness = np.empty(n_pop, dtype=float)
    for i in range(n_pop):
        fitness[i] = float(objective(X[i]))
    fes = n_pop

    pbest = X.copy()
    pbest_f = fitness.copy()
    g_idx = int(np.argmin(pbest_f))
    gbest = pbest[g_idx].copy()
    gbest_f = float(pbest_f[g_idx])
    history = [(fes, gbest_f)]
    iterations = 0
    if on_generation is not None:
        on_generation(fes, X.copy(), gbest.copy(), gbest_f)

    while fes < max_fes:
        # Inertia shrinks as the evaluation budget is used up, so the swarm
        # explores early and exploits late. Same schedule basis as HHO energy.
        progress = fes / max_fes
        w = w_max - (w_max - w_min) * progress

        r1 = rng.random((n_pop, dim))
        r2 = rng.random((n_pop, dim))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        np.clip(V, -vmax, vmax, out=V)
        # Reflecting wall: a coordinate that would leave the box is placed on
        # the boundary and its velocity is reversed. Without this, clipping
        # alone sticks the particle to the wall and the swarm remembers that
        # point as a best position.
        proposed = X + V
        too_low = proposed < lb
        too_high = proposed > ub
        V[too_low | too_high] *= -1.0
        np.clip(proposed, lb, ub, out=X)

        n_eval = min(n_pop, max_fes - fes)
        new_f = np.empty(n_eval, dtype=float)
        for i in range(n_eval):
            new_f[i] = float(objective(X[i]))
        fes += n_eval
        iterations += 1

        improved = np.flatnonzero(new_f < pbest_f[:n_eval])
        if improved.size:
            pbest[improved] = X[improved]
            pbest_f[improved] = new_f[improved]

        g_idx = int(np.argmin(pbest_f))
        if pbest_f[g_idx] < gbest_f:
            gbest_f = float(pbest_f[g_idx])
            gbest = pbest[g_idx].copy()

        history.append((fes, gbest_f))
        if on_generation is not None:
            on_generation(fes, X.copy(), gbest.copy(), gbest_f)

    return {
        "best_fitness": gbest_f,
        "best_position": gbest,
        "history": history,
        "evaluations": fes,
        "iterations": iterations,
    }
