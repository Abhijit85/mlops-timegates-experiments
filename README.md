# MLOps Time‑Bounded Gates — Experiments

This repository contains the code to reproduce **time‑bounded gating** and **metric‑availability** experiments for the paper:

> *A Quantified Process to Optimize Trade‑Offs in MLOps Pipelines (Short Paper, WIP)* (double‑blind).

It implements:
- A minimal build tuple **⟨P,S,D,Tᵐˡ⟩** as versioned artifacts
- **Absolute / Delta** acceptance gates (ideal and **time‑bounded**)
- A practical **metric‑availability** check using progressive evaluation slices
- **Budget sweeps** over *(τ_label, τ_train, τ_eval)* and Pareto extraction

Quickstart:
```bash
conda create -y -n mlops_timegates python=3.10
conda activate mlops_timegates
pip install -r requirements.txt

# tabular demo
python -m experiments.run_experiment --config configs/tabular_baseline.yaml --seed 7

# budget sweep + pareto
python -m experiments.sweep_budgets --config configs/tabular_sweep.yaml --seeds 3
python -m experiments.pareto --runs_dir artifacts/runs --out_csv artifacts/pareto.csv
```
