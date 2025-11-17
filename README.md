# MLOps Time‑Bounded Gates — Experiments

This repository contains the code to reproduce **time‑bounded gating** and **metric‑availability** experiments for the paper:

> *A Quantified Process to Optimize Trade‑Offs in MLOps Pipelines (Short Paper, WIP)* (double‑blind).

It implements:
- A persisted build tuple **⟨P,S,D,Tᵐˡ⟩** via a registry of `BuildState` artifacts (producer/system/datasets/time window/metrics metadata)
- **Absolute / Delta** acceptance gates – both ideal and **Δτ‑bounded** variants backed by required/optional step feasibility
- A practical **metric‑availability** check using progressive evaluation slices, now wired into promotion decisions
- **Budget sweeps** over *(τ_label, τ_train, τ_eval)* and Pareto extraction
- A Kubeflow Pipelines prototype with conditional nodes whose defaults are derived from the Δτ planner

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

The tabular configurations default to a locally cached OpenML Adult dataset stored at `data/openml/adult_openml.csv`.  
Set `data.use_local_csv` / `data.local_csv_path` / `data.local_target_column` to point at a different CSV if needed; remote OpenML fetches are disabled by default.

## Build registry & promotion

Each `experiments.run_experiment` invocation materializes a `BuildState` and appends it to `artifacts/registry/build_states.json`.  
Entries capture:
- **P** (producer) – run id, seed, and optional provenance metadata
- **S** (system) – model/training/scope configuration hash
- **D** (datasets) – dataset identifiers and split sizes
- **Tᵐˡ** (time window) – Δτ, τ_label/train/eval, step selections, and total budget consumed
- Metrics for the build and the previous promoted run  

Promotion now requires `Gate_abs^Δτ ∧ Gate_rel^Δτ ∧ M(Bᵢ,Bᵢ₊₁)=1`. Delta gates fall back gracefully when no prior metrics exist.

## Δτ-aware steps

Budgets are derived from a declarative `steps` section. Required steps must fit inside Δτ, while optional steps are greedily chosen by gain density:

```yaml
steps:
  required:
    - name: BaseLabeling
      kind: label        # label/train/eval
      budget_hours: 0.05
      cost: {setup: 0.01, exec: 0.04}
  optional:
    - name: ExtraEval
      kind: eval
      budget_hours: 0.02
      cost: {setup: 0.005, exec: 0.015}
      gain: 0.6          # relative quality gain
```

The resulting plan (selected steps, feasibility, and τ allocations) is surfaced in `metrics.json` and feeds the gating functions.

## Kubeflow prototype

`src/pipelines/timegated_kfp.py` provides `build_timegated_pipeline(plan, steps_cfg)` which produces a TFX-style Kubeflow pipeline.  
Optional nodes (extra labeling, extended training, richer evaluation) are wrapped in `dsl.Condition`s controlled by boolean pipeline parameters with defaults sourced from the Δτ planner. This prototype lets you promote the same budgeting policy into an orchestrated TFX/Kubeflow deployment.
