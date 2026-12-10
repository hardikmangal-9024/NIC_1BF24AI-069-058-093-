"""Classical continuous benchmark functions for the NIC AAT comparison.

All functions are minimization problems. The known optimum value is 0.
Ranges follow the usual settings in Yao, Liu and Lin (1999).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Schwefel's global minimizer, and the constant that makes f(x*) = 0.
SCHWEFEL_X = 420.9687463599826
SCHWEFEL_C = float(SCHWEFEL_X * np.sin(np.sqrt(SCHWEFEL_X)))


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x * x))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def rastrigin(x: np.ndarray) -> float:
    #  x^2 + 10 (1 - cos) is the same function as the usual 10D + sum(x^2 - 10 cos)
    #  form, but it does not cancel 10D against -10D when x is near the origin.
    return float(np.sum(x * x + 10.0 * (1.0 - np.cos(2.0 * np.pi * x))))


def ackley(x: np.ndarray) -> float:
    d = x.size
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / d))
    term2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x)) / d)
    return float(term1 + term2 + 20.0 + np.e)


def griewank(x: np.ndarray) -> float:
    indices = np.arange(1, x.size + 1, dtype=float)
    return float(np.sum(x * x) / 4000.0 - np.prod(np.cos(x / np.sqrt(indices))) + 1.0)


def schwefel(x: np.ndarray) -> float:
    return float(SCHWEFEL_C * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


@dataclass(frozen=True)
class Benchmark:
    key: str
    name: str
    func: Callable[[np.ndarray], float]
    lb: float
    ub: float
    formula: str
    properties: str
    category: str  # "unimodal" or "multimodal"

    def optimum_point(self, dim: int) -> np.ndarray:
        if self.key == "rosenbrock":
            return np.ones(dim)
        if self.key == "schwefel":
            return np.full(dim, SCHWEFEL_X)
        return np.zeros(dim)


def get_benchmarks() -> list[Benchmark]:
    return [
        Benchmark(
            key="sphere",
            name="Sphere",
            func=sphere,
            lb=-100.0,
            ub=100.0,
            formula="sum_i x_i^2",
            properties="Unimodal, separable. A smooth bowl. Tests convergence speed.",
            category="unimodal",
        ),
        Benchmark(
            key="rosenbrock",
            name="Rosenbrock",
            func=rosenbrock,
            lb=-30.0,
            ub=30.0,
            formula="sum_i [100 (x_{i+1} - x_i^2)^2 + (x_i - 1)^2]",
            properties="Unimodal, non-separable. A narrow curved valley. Tests whether the search can follow a ridge.",
            category="unimodal",
        ),
        Benchmark(
            key="rastrigin",
            name="Rastrigin",
            func=rastrigin,
            lb=-5.12,
            ub=5.12,
            formula="10 D + sum_i [x_i^2 - 10 cos(2 pi x_i)]",
            properties="Multimodal, separable. Many regularly spaced local minima.",
            category="multimodal",
        ),
        Benchmark(
            key="ackley",
            name="Ackley",
            func=ackley,
            lb=-32.0,
            ub=32.0,
            formula="-20 exp(-0.2 sqrt(mean x^2)) - exp(mean cos(2 pi x)) + 20 + e",
            properties="Multimodal. An almost flat outer region with a steep hole at the origin.",
            category="multimodal",
        ),
        Benchmark(
            key="griewank",
            name="Griewank",
            func=griewank,
            lb=-600.0,
            ub=600.0,
            formula="sum_i x_i^2 / 4000 - prod_i cos(x_i / sqrt(i)) + 1",
            properties="Multimodal, non-separable. Local optima from the cosine product, with a global bowl.",
            category="multimodal",
        ),
        Benchmark(
            key="schwefel",
            name="Schwefel",
            func=schwefel,
            lb=-500.0,
            ub=500.0,
            formula="418.9829 D - sum_i x_i sin(sqrt(|x_i|))",
            properties="Multimodal and deceptive. The global minimum sits near the corner of the search space, far from the next-best local minima.",
            category="multimodal",
        ),
    ]


def check_optima(dim: int = 30, tol: float = 1e-6) -> None:
    """Fail fast if a benchmark is not actually 0 at its known minimizer."""
    for bench in get_benchmarks():
        value = bench.func(bench.optimum_point(dim))
        if abs(value) > tol:
            raise AssertionError(f"{bench.name} optimum check failed: f(x*) = {value}")
