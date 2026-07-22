# MLOps Time‑Bounded Gates — Experiments

This repository contains the code to reproduce **time‑bounded gating** and **metric‑availability** experiments for the paper:

It implements:
- A persisted build tuple **⟨P,S,D,Tᵐˡ⟩** via a registry of `BuildState` artifacts (producer/system/datasets/time window/metrics metadata)
- **Absolute / Delta** acceptance gates – both ideal and **Δτ‑bounded** variants backed by required/optional step feasibility
- A practical **metric‑availability** check using progressive evaluation slices, now wired into promotion decisions
- **Budget sweeps** over *(τ_label, τ_train, τ_eval)* and Pareto extraction
- An optional **NLI sweep** path for GLUE RTE + BERT-base under the same Δτ budgeting model
- A Kubeflow Pipelines prototype with conditional nodes whose defaults are derived from the Δτ planner

Current TimeGate notes:
- `TimeGate_experiment_status.md` records the current experiment state, honest framing, and next runs for the TimeGate paper work.
- `ADDED_BASELINES.md` summarizes the added post-hoc baseline families and synthetic validation path.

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

# NLI demo (GLUE RTE + BERT-base)
python -m experiments.run_nli --config configs/nlp_nli_sweep.yaml --seed 7

# vision demo (ImageNet subset + ResNet-50, pretrained weights cached after first download)
python -m experiments.run_experiment --config configs/vision_baseline.yaml --seed 7

# VOC 2012 (detection / segmentation)
PYTHONPATH=src python -m experiments.run_voc --config configs/voc_detection_baseline.yaml --seed 7
PYTHONPATH=src python -m experiments.run_voc --config configs/voc_segmentation_baseline.yaml --seed 7
```

### Upstream resources
- **XGBoost** (Python package) – [https://pypi.org/project/xgboost/](https://pypi.org/project/xgboost/)
- **ResNet-50 pretrained weights** – downloaded automatically from [https://download.pytorch.org/models/resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) via `torchvision`.
- **OpenML Adult dataset** – [https://www.openml.org/d/1590](https://www.openml.org/d/1590) (mirrored locally at `data/openml/adult_openml.csv`).
- **Vision dataset (Imagenette subset)** – install from [https://github.com/fastai/imagenette](https://github.com/fastai/imagenette) (we expect the archive such as `imagenette2-320.tgz` extracted under `data/vision/imagenette/`). CIFAR-10 fallback is fetched from [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html) if the folder is absent.

Each run now lands under `artifacts/runs/<session>/task_<timestamp>_s<seed>/` with a `logs/run.log` summary. Sweeps automatically reuse a `sweep_<timestamp>` session so the grid’s seeds share a dated parent folder; override via `RUNS_SESSION_DIR` to group runs manually.

The Pareto helper now writes τ_label/train/eval allocations into `artifacts/pareto.csv` and saves a scatter plot highlighting the frontier at `artifacts/pareto.png`.
- Plot legend recap: blue dots are **Total runs** (dominated or not), green dots mark **Pareto runs**, and the dashed green curve traces the Pareto frontier.
- For a MATLAB-style 3D view with the colorbar offset to the right, run  
  `python -m experiments.pareto3d --runs_dir artifacts/runs/<session_dir> --out_plot artifacts/pareto_3d.png`.
- Vision runs now simulate the ImageNet → ResNet-50 pipeline: τ_label reveals additional labeled images, τ_train caps the number of epochs/time via Δτ, and the evaluation budget controls how much of the validation split is surfaced for gating.
- ResNet-50 now loads pretrained ImageNet weights via `torchvision` (downloaded on first use); set `train.pretrained: false` if you want to train from scratch.
- If torchvision throws an SSL certificate error while downloading weights on macOS, run Apple’s “Install Certificates.command” for your Python installation or export `SSL_CERT_FILE=$(python -m certifi)` before launching the vision job. The weights are cached under `~/.cache/torch/hub/checkpoints/`, so it’s a one-time download per machine.

The tabular configurations now fetch the OpenML Adult dataset directly, but any CSV pointed to by `data.local_csv_path` is auto-detected and preferred; flip `data.use_local_csv` to force local-only mode if you are completely offline.

## Experiment design at a glance

The experiments stress-test the formal Δτ framework by running controlled, time-budgeted builds that mimic common MLOps choices.

- **Goal** – With a fixed Δτ, decide how to split time across labeling, training, and evaluation so model quality (e.g., F1) is maximized while total runtime stays under budget. The search is multi-objective: higher accuracy with lower compute.
- **Pipelines under test** – A vision pipeline (ImageNet + ResNet-50) where labeling is simulated by gradually revealing labels, and a structured-data pipeline (OpenML/Kaggle tabular tasks with XGBoost gradient boosting) where labeling adds rows and training is capped by wall-clock limits.
- **Calibration + simulation** – For each stage we empirically measure scope functions (work accomplished per hour), then simulate successive builds Bᵢ → Bᵢ₊₁ under varying Δτ to record labeled samples, epochs, evaluation sizes, and resulting metrics.
- **Metric availability** – Every simulated build logs M(Bᵢ,Bᵢ₊₁) to verify evaluation slices reproduce prior performance and guard against regressions.
- **Pareto sweeps** – Exhaustive sweeps over (τ_label, τ_train, τ_eval) trace Pareto-efficient splits for different budgets, revealing practical policies (e.g., 30% labeling / 70% training) instead of “more time everywhere.”

Together these steps validate that principled time allocation—not simply larger budgets—yields cost-efficient, high-performing pipeline updates.

### Pareto sweeps in detail

0. **Slice templates** – `metric_slices` defines the evaluation coverage fractions (default [0.05, 0.2, 0.5, 1.0]). Sweeps optionally take `sweep.metric_slices` (multiple templates, e.g., `[0.08, 0.3, 0.6, 1.0]`) and iterate them *before* seeds so every Δτ point is stress-tested under several slice policies.
1. **Budget grid** – For each total Δτ we enumerate feasible triples (τ_label, τ_train, τ_eval) that satisfy τ_label + τ_train + τ_eval ≤ Δτ (see `configs/tabular_sweep.yaml`).
2. **Simulated build** – `python -m experiments.sweep_budgets ...` runs the full pipeline for every triple×slice, respecting the calibrated scope functions (labeling adds rows, training is time-limited, evaluation grows slices).
3. **Frontier extraction** – Each run records quality (F1) and total cost; `python -m experiments.pareto --runs_dir ...` filters nondominated points to map the Pareto Frontier.
4. **Policy readout** – The resulting CSV pinpoints trade-offs (e.g., if Δτ=0.3 h, 0.1/0.15/0.05 splits beat longer labeling), giving teams actionable “sweet spots” without exceeding the budget.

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

## Bayes-Weighted Crossover Prediction

Predicts where TimeGate and ci-Bayes(1,1) switch dominance, from the empirical data accuracy distribution, without running new sweeps. Adds a theory-light contribution to the paper that potentially earns champion reviewers.

See `bayes_crossover_spec.md` for the full derivation and validation criteria.

---

## Quickstart

```bash
# Hate (you already have both inputs):
python3 bayes_crossover.py \
    --pool /mnt/data1/achakr40/mlops-timegates-experiments/logs/tweeteval_hate_pool.jsonl \
    --disagreement-csv /mnt/data1/achakr40/mlops-timegates-experiments/artifacts/hard_cycle_post_hoc_tweeteval_hate_disagreement.csv \
    --budgets 5 10 20 50 100 \
    --bandwidth scott silverman \
    --out artifacts/bayes_crossover_tweeteval_hate.csv \
    --dataset-name tweeteval_hate

# Skewed:
python3 bayes_crossover.py \
    --pool /mnt/data1/achakr40/mlops-timegates-experiments/logs/tweeteval_skewed_pool.jsonl \
    --disagreement-csv /mnt/data1/achakr40/mlops-timegates-experiments/artifacts/hard_cycle_post_hoc_tweeteval_skewed_disagreement.csv \
    --budgets 5 10 20 50 100 \
    --bandwidth scott silverman \
    --out artifacts/bayes_crossover_tweeteval_skewed.csv \
    --dataset-name tweeteval_skewed

# AG News (after training completes; remember to use extended theta in the
# disagreement runner -- 0.55 ... 0.90 was tuned for hate but AG News
# clusters at ~0.95, so extend to 0.95 there):
python3 bayes_crossover.py \
    --pool /mnt/data1/achakr40/mlops-timegates-experiments/logs/agnews_pool.jsonl \
    --disagreement-csv /mnt/data1/achakr40/mlops-timegates-experiments/artifacts/hard_cycle_post_hoc_agnews_disagreement.csv \
    --budgets 5 10 20 50 100 \
    --bandwidth scott silverman \
    --out artifacts/bayes_crossover_agnews.csv \
    --dataset-name agnews
```

Each invocation writes three CSVs:
- `bayes_crossover_<dataset>.csv` — per-(B, θ, bandwidth) analytical advantage
- `bayes_crossover_<dataset>_predictions.csv` — predicted θ* per B
- `bayes_crossover_<dataset>_validation.csv` — predicted vs empirical θ*, residuals

Validation rows print to stdout as a summary table at the end.

---

## What the synthetic validation shows

Tested against a 36-cycle pool drawn from truncnorm(mean=0.78, std=0.06) — a realistic stand-in for a model performing around 0.78 accuracy with normal variance. Verified:

- **Analytic vs Monte Carlo agreement:** 25/27 cells within 4pp; the two outliers are at the +0.04 boundary and are MC sampling noise, not implementation bugs.
- **Asymptotic convergence to mode:** for unimodal f, θ* → mode within ±0.01 as B grows. Confirmed cleanly for truncnorm(mean=0.85, std=0.05): θ* = 0.857, 0.852, 0.848, 0.840 at B = 10, 50, 100, 500.
- **KDE round-trip from 36 samples:** predicted θ* matches true-distribution θ* within ~0.02 at most B values, with one outlier at B=20 (residual 0.09) reflecting KDE bandwidth sensitivity.
- **End-to-end against synthetic disagreement CSV:** 7/10 cells within 0.10 of empirical, 4/10 within 0.05. Mean residual 0.068, max 0.132. Outliers at small B (noisy empirical estimate from few disagreements) and at large B (KDE resolution limit).

**Expected outcome for real data:** moderate validation. If your three datasets give residuals in the 0.05-0.10 range across most cells, write the prediction as the "approximate but correct in shape" framing. If they're worse, revert to characterization-only and the theory section becomes future work.

---

## Two known failure modes

1. **Bimodal accuracy distributions.** The procedure assumes a single dominant crossover. If f has two well-separated modes, the advantage curve has multiple sign changes and the procedure returns the first (lowest θ). Before publishing the prediction, plot a histogram of full_acc from each pool to confirm unimodality.

2. **Very small or very large B.** At B ≤ 5 the disagreement events are too rare for reliable empirical θ*; at B ≥ 200 with only 36 cycles the KDE doesn't resolve f well enough. Most paper-relevant B values (10, 20, 50, 100) sit in the sweet spot.

---

## Files in this bundle

- `bayes_crossover_spec.md` — full derivation: disagreement window, Bayes-weighted advantage, asymptotic-mode result, validation criteria, paper-reporting template.
- `bayes_crossover.py` — solver and CLI.
- `README.md` — this file.
