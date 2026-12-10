"""Create a 2D animated demonstration of the PSO and HHO implementations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import numpy as np

from benchmarks import rastrigin
from hho import harris_hawks_optimization
from pso import particle_swarm_optimization

PSO_COLOR = "#0072B2"
HHO_COLOR = "#D55E00"


def _capture(frames: list[dict]):
    def record(evaluations, positions, best_position, best_fitness):
        frames.append(
            {
                "evaluations": evaluations,
                "positions": positions,
                "best_position": best_position,
                "best_fitness": best_fitness,
            }
        )

    return record


def create_animation(out_path: Path, pop: int = 24, max_fes: int = 1200, frame_count: int = 80) -> None:
    if pop < 2 or max_fes < pop or frame_count < 2:
        raise ValueError("pop must be >= 2, max_fes >= pop, and frames >= 2")

    lb, ub, dim = -5.12, 5.12, 2
    init_rng = np.random.default_rng(42)
    initial_positions = init_rng.uniform(lb, ub, size=(pop, dim))
    pso_frames: list[dict] = []
    hho_frames: list[dict] = []

    pso_result = particle_swarm_optimization(
        rastrigin,
        lb,
        ub,
        dim,
        pop,
        max_fes,
        np.random.default_rng(100_042),
        initial_positions,
        on_generation=_capture(pso_frames),
    )
    hho_result = harris_hawks_optimization(
        rastrigin,
        lb,
        ub,
        dim,
        pop,
        max_fes,
        np.random.default_rng(200_042),
        initial_positions,
        on_generation=_capture(hho_frames),
    )

    if pso_result["evaluations"] != max_fes or hho_result["evaluations"] != max_fes:
        raise RuntimeError("Both optimizers must use the full evaluation budget")

    x = np.linspace(lb, ub, 220)
    xx, yy = np.meshgrid(x, x)
    zz = 20.0 * 2 + (xx**2 - 10.0 * np.cos(2.0 * np.pi * xx)) + (yy**2 - 10.0 * np.cos(2.0 * np.pi * yy))
    evaluation_grid = np.linspace(pop, max_fes, frame_count, dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), sharex=True, sharey=True)
    fig.suptitle(
        f"PSO vs HHO search on 2D Rastrigin\n"
        f"Same initial population · same {max_fes:,}-evaluation budget",
        fontsize=13,
    )
    states = []
    for ax, frames, label, color in zip(
        axes,
        (pso_frames, hho_frames),
        ("Particle Swarm Optimization (PSO)", "Harris Hawks Optimization (HHO)"),
        (PSO_COLOR, HHO_COLOR),
    ):
        ax.contourf(xx, yy, zz, levels=np.linspace(0, 90, 19), cmap="viridis", extend="max")
        ax.set_title(label)
        ax.set_xlabel("x₁")
        ax.set_xlim(lb, ub)
        ax.set_ylim(lb, ub)
        ax.set_aspect("equal")
        ax.grid(alpha=0.18)
        population = ax.scatter([], [], s=24, color=color, alpha=0.8, label="population")
        best_path, = ax.plot([], [], color="white", lw=1.5, alpha=0.9, label="best-so-far path")
        best_marker = ax.scatter([], [], s=120, marker="*", color="red", edgecolor="white", linewidth=0.8, label="best found")
        status = ax.text(
            0.03,
            0.97,
            "",
            transform=ax.transAxes,
            va="top",
            color="white",
            fontsize=9,
            bbox={"facecolor": "black", "alpha": 0.58, "edgecolor": "none", "pad": 5},
        )
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)

        evals = np.array([frame["evaluations"] for frame in frames])
        indices = np.clip(np.searchsorted(evals, evaluation_grid, side="right") - 1, 0, len(frames) - 1)
        selected = [frames[index] for index in indices]
        states.append((selected, population, best_path, best_marker, status))

    axes[0].set_ylabel("x₂")
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    def update(frame_index: int):
        artists = []
        for selected, population, best_path, best_marker, status in states:
            state = selected[frame_index]
            path = np.array([item["best_position"] for item in selected[: frame_index + 1]])
            population.set_offsets(state["positions"])
            best_path.set_data(path[:, 0], path[:, 1])
            best_marker.set_offsets(state["best_position"][None, :])
            status.set_text(
                f"Evaluations: {state['evaluations']:,}/{max_fes:,}\n"
                f"Best fitness: {state['best_fitness']:.3e}"
            )
            artists.extend((population, best_path, best_marker, status))
        return artists

    animation = FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=120,
        blit=False,
        repeat=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(out_path, writer=PillowWriter(fps=8), dpi=100)
    plt.close(fig)
    print(f"Saved animation: {out_path.resolve()}")
    print(f"Final 2D Rastrigin best: PSO {pso_result['best_fitness']:.6e} | HHO {hho_result['best_fitness']:.6e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate a 2D PSO vs HHO optimization demo.")
    parser.add_argument("--out", type=Path, default=Path("results/search_demo.gif"), help="Output GIF path")
    parser.add_argument("--pop", type=int, default=24, help="Population size")
    parser.add_argument("--fes", type=int, default=1200, help="Function-evaluation budget per algorithm")
    parser.add_argument("--frames", type=int, default=80, help="Number of GIF frames")
    args = parser.parse_args()
    create_animation(args.out, pop=args.pop, max_fes=args.fes, frame_count=args.frames)


if __name__ == "__main__":
    main()
