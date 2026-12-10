# PSO vs Harris Hawks Optimization

Simulation for the Nature Inspired Computing AAT (2024 B). It compares Particle Swarm Optimization and Harris Hawks Optimization on six benchmark functions under the same evaluation budget, then writes a report from the actual runs.

## Run

```
python simulate.py
```

That uses dimension 30, population 30, 15,000 function evaluations, and 30 paired runs. It writes:

- `REPORT.md` — the submission report (add team names before you turn it in)
- `results/summary.csv` and `results/runs.csv`
- `results/convergence.png`, `results/boxplots.png`, `results/runtime.png`

## Visual demo

To create a presentation-ready animation of both algorithms searching the same 2D Rastrigin function from the same initial population:

```
python visualize.py
```

The GIF is saved to `results/search_demo.gif`. This is a visual demonstration of the implemented optimizers; the statistical study in `REPORT.md` remains the separate 30-dimensional experiment.

A shorter check:

```
python simulate.py --dim 10 --pop 20 --fes 2000 --runs 5 --out results_quick --report REPORT_quick.md
```

Dependencies are listed in `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `pillow`).
