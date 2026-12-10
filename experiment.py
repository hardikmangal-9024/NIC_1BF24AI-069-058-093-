"""Fair PSO vs HHO study: equal budget, shared initial populations,  paired runs."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from benchmarks import Benchmark
from hho import harris_hawks_optimization
from pso import particle_swarm_optimization

PSO_COLOR = "#0072B2"
HHO_COLOR = "#D55E00"
GRID_POINTS = 200


def _resample(history: list[tuple[int, float]], grid: np.ndarray) -> np.ndarray:
    fes = np.array([item[0] for item in history], dtype=float)
    best = np.array([item[1] for item in history], dtype=float)
    index = np.searchsorted(fes, grid, side="right") - 1
    index = np.clip(index, 0, len(best) - 1)
    return best[index]


def _curve_at(grid: np.ndarray, curve: np.ndarray, max_fes: int, fraction: float) -> float:
    index = int(np.argmin(np.abs(grid - fraction * max_fes)))
    return float(curve[index])


def run_study(
    benchmarks: list[Benchmark],
    dim: int,
    pop: int,
    max_fes: int,
    runs: int,
    seed: int,
    out_dir: Path,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 2.0,
    c2: float = 2.0,
    vmax_factor: float = 0.2,
    beta: float = 1.5,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(pop, max_fes, GRID_POINTS)
    payload_benchmarks = []
    run_rows = []

    for bench_number, bench in enumerate(benchmarks, start=1):
        print(f"[{bench_number}/{len(benchmarks)}] {bench.name}", flush=True)
        pso_bests = np.empty(runs)
        hho_bests = np.empty(runs)
        pso_times = np.empty(runs)
        hho_times = np.empty(runs)
        pso_iters = np.empty(runs)
        hho_iters = np.empty(runs)
        pso_curves = np.empty((runs, GRID_POINTS))
        hho_curves = np.empty((runs, GRID_POINTS))
        started = time.perf_counter()

        for run in range(runs):
            run_seed = seed + run
            init_rng = np.random.default_rng(run_seed)
            X0 = init_rng.uniform(bench.lb, bench.ub, size=(pop, dim))

            t0 = time.perf_counter()
            pso = particle_swarm_optimization(
                bench.func,
                bench.lb,
                bench.ub,
                dim,
                pop,
                max_fes,
                np.random.default_rng(run_seed + 100_000),
                X0,
                w_max=w_max,
                w_min=w_min,
                c1=c1,
                c2=c2,
                vmax_factor=vmax_factor,
            )
            pso_times[run] = time.perf_counter() - t0

            t0 = time.perf_counter()
            hho = harris_hawks_optimization(
                bench.func,
                bench.lb,
                bench.ub,
                dim,
                pop,
                max_fes,
                np.random.default_rng(run_seed + 200_000),
                X0,
                beta=beta,
            )
            hho_times[run] = time.perf_counter() - t0

            pso_bests[run] = pso["best_fitness"]
            hho_bests[run] = hho["best_fitness"]
            pso_iters[run] = pso["iterations"]
            hho_iters[run] = hho["iterations"]
            pso_curves[run] = _resample(pso["history"], grid)
            hho_curves[run] = _resample(hho["history"], grid)

            run_rows.append(
                {
                    "function": bench.name,
                    "run": run + 1,
                    "seed": run_seed,
                    "pso_best": pso["best_fitness"],
                    "hho_best": hho["best_fitness"],
                    "pso_seconds": pso_times[run],
                    "hho_seconds": hho_times[run],
                    "pso_iterations": pso["iterations"],
                    "hho_iterations": hho["iterations"],
                    "pso_evaluations": pso["evaluations"],
                    "hho_evaluations": hho["evaluations"],
                }
            )

        differences = pso_bests - hho_bests
        if np.allclose(differences, 0.0):
            stat, p_value = 0.0, 1.0
        else:
            stat, p_value = wilcoxon(
                pso_bests,
                hho_bests,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
            stat = float(stat)

        record = {
            "key": bench.key,
            "name": bench.name,
            "formula": bench.formula,
            "properties": bench.properties,
            "category": bench.category,
            "lb": bench.lb,
            "ub": bench.ub,
            "pso_bests": pso_bests,
            "hho_bests": hho_bests,
            "pso_times": pso_times,
            "hho_times": hho_times,
            "pso_mean_iters": float(np.mean(pso_iters)),
            "hho_mean_iters": float(np.mean(hho_iters)),
            "pso_curve_mean": pso_curves.mean(axis=0),
            "hho_curve_mean": hho_curves.mean(axis=0),
            "pso_curve_q25": np.percentile(pso_curves, 25, axis=0),
            "pso_curve_q75": np.percentile(pso_curves, 75, axis=0),
            "hho_curve_q25": np.percentile(hho_curves, 25, axis=0),
            "hho_curve_q75": np.percentile(hho_curves, 75, axis=0),
            "wilcoxon_stat": float(stat),
            "p_value": float(p_value),
        }
        payload_benchmarks.append(record)
        print(
            f"    PSO mean {pso_bests.mean():.4e} | HHO mean {hho_bests.mean():.4e} | "
            f"p = {p_value:.4g} | {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    payload = {
        "dim": dim,
        "pop": pop,
        "max_fes": max_fes,
        "runs": runs,
        "seed": seed,
        "w_max": w_max,
        "w_min": w_min,
        "c1": c1,
        "c2": c2,
        "vmax_factor": vmax_factor,
        "beta": beta,
        "grid": grid,
        "benchmarks": payload_benchmarks,
    }
    _write_csv(out_dir, payload, run_rows)
    _plot_convergence(out_dir, payload)
    _plot_boxplots(out_dir, payload)
    _plot_runtime(out_dir, payload)
    np.savez_compressed(
        out_dir / "convergence_grid.npz",
        grid=grid,
        **{
            f"{record['key']}_{algo}": record[f"{algo}_curve_mean"]
            for record in payload_benchmarks
            for algo in ("pso", "hho")
        },
    )
    return payload


def _write_csv(out_dir: Path, payload: dict, run_rows: list[dict]) -> None:
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "function",
                "category",
                "pso_best",
                "pso_worst",
                "pso_median",
                "pso_mean",
                "pso_std",
                "hho_best",
                "hho_worst",
                "hho_median",
                "hho_mean",
                "hho_std",
                "pso_mean_seconds",
                "hho_mean_seconds",
                "pso_mean_iterations",
                "hho_mean_iterations",
                "wilcoxon_stat",
                "p_value",
            ]
        )
        for record in payload["benchmarks"]:
            pso = record["pso_bests"]
            hho = record["hho_bests"]
            writer.writerow(
                [
                    record["name"],
                    record["category"],
                    f"{pso.min():.10e}",
                    f"{pso.max():.10e}",
                    f"{np.median(pso):.10e}",
                    f"{pso.mean():.10e}",
                    f"{pso.std(ddof=1):.10e}",
                    f"{hho.min():.10e}",
                    f"{hho.max():.10e}",
                    f"{np.median(hho):.10e}",
                    f"{hho.mean():.10e}",
                    f"{hho.std(ddof=1):.10e}",
                    f"{record['pso_times'].mean():.6f}",
                    f"{record['hho_times'].mean():.6f}",
                    f"{record['pso_mean_iters']:.2f}",
                    f"{record['hho_mean_iters']:.2f}",
                    f"{record['wilcoxon_stat']:.6g}",
                    f"{record['p_value']:.6e}",
                ]
            )

    runs_path = out_dir / "runs.csv"
    with runs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0].keys()))
        writer.writeheader()
        for row in run_rows:
            writer.writerow(
                {
                    key: (f"{value:.10e}" if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )


def _for_log(values: np.ndarray) -> np.ndarray:
    """Keep real positive fitness on a log axis. Only non-positive values are moved."""
    out = np.asarray(values, dtype=float).copy()
    invalid = ~np.isfinite(out) | (out <= 0)
    out[invalid] = 1e-18
    return out


def _plot_convergence(out_dir: Path, payload: dict) -> None:
    records = payload["benchmarks"]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.3))
    grid = payload["grid"]
    for ax, record in zip(axes.ravel(), records):
        ax.plot(grid, _for_log(record["pso_curve_mean"]), color=PSO_COLOR, lw=1.8, label="PSO")
        ax.plot(grid, _for_log(record["hho_curve_mean"]), color=HHO_COLOR, lw=1.8, label="HHO")
        ax.fill_between(
            grid,
            _for_log(record["pso_curve_q25"]),
            _for_log(record["pso_curve_q75"]),
            color=PSO_COLOR,
            alpha=0.18,
            linewidth=0,
        )
        ax.fill_between(
            grid,
            _for_log(record["hho_curve_q25"]),
            _for_log(record["hho_curve_q75"]),
            color=HHO_COLOR,
            alpha=0.18,
            linewidth=0,
        )
        ax.set_yscale("log")
        ax.set_title(record["name"])
        ax.set_xlabel("Function evaluations")
        ax.set_ylabel("Best fitness")
        ax.grid(True, which="both", alpha=0.3)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        f"Mean best-so-far fitness, {payload['runs']} runs, D = {payload['dim']}. Band: interquartile range.",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "convergence.png", bbox_inches="tight")
    plt.close(fig)


def _plot_boxplots(out_dir: Path, payload: dict) -> None:
    records = payload["benchmarks"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8), constrained_layout=True)
    for ax, record in zip(axes.ravel(), records):
        data = [
            np.log10(_for_log(record["pso_bests"])),
            np.log10(_for_log(record["hho_bests"])),
        ]
        box = ax.boxplot(
            data,
            tick_labels=["PSO", "HHO"],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.4},
            whiskerprops={"linewidth": 1.1},
            capprops={"linewidth": 1.1},
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.7},
        )
        for patch, color in zip(box["boxes"], (PSO_COLOR, HHO_COLOR)):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(record["name"])
        ax.set_ylabel("log10(final best fitness)")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(
        f"Spread of the final best fitness over {payload['runs']} runs (lower is better)",
        fontsize=12,
    )
    fig.savefig(out_dir / "boxplots.png")
    plt.close(fig)


def _plot_runtime(out_dir: Path, payload: dict) -> None:
    records = payload["benchmarks"]
    labels = [record["name"] for record in records]
    pso_t = [float(record["pso_times"].mean()) for record in records]
    hho_t = [float(record["hho_times"].mean()) for record in records]
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.2, 4.4), constrained_layout=True)
    ax.bar(x - width / 2, pso_t, width, label="PSO", color=PSO_COLOR)
    ax.bar(x + width / 2, hho_t, width, label="HHO", color=HHO_COLOR)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean wall-clock time per run (seconds)")
    ax.set_title("Runtime at the same function-evaluation budget")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(out_dir / "runtime.png")
    plt.close(fig)


def checkpoint_value(payload: dict, record: dict, algo: str, fraction: float) -> float:
    curve = record[f"{algo}_curve_mean"]
    return _curve_at(payload["grid"], curve, payload["max_fes"], fraction)
