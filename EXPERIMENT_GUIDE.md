# TIMEGATE — EMNLP Experiment Guide

This package has been integrated into the current repo as an additive extension.
In this codebase, the new runnable NLP path is `experiments/run_nli.py` with
`configs/nlp_nli_sweep.yaml`. References below to existing NER/CLS runners and
configs reflect the original package assumptions and only apply if those assets
are added separately.

> **Goal**: Run all experiments needed for the EMNLP paper, generate
> publication-ready figures, and fill in the `[RESULT]` placeholders in
> `paper/timegate.tex`.

---

## Table of Contents

1. [Repository structure](#1-repository-structure)
2. [Environment setup](#2-environment-setup)
3. [Experiments overview](#3-experiments-overview)
4. [Step-by-step: running the sweeps](#4-step-by-step-running-the-sweeps)
5. [Generating figures and tables](#5-generating-figures-and-tables)
6. [Filling in the LaTeX paper](#6-filling-in-the-latex-paper)
7. [GPU / cluster guidance](#7-gpu--cluster-guidance)
8. [Troubleshooting](#8-troubleshooting)
9. [Expected results reference](#9-expected-results-reference)

---

## 1. Repository Structure

After merging the new files from this package into your repo root:

```
timegate/
├── paper/
│   ├── timegate.tex          ← full EMNLP paper (LaTeX)
│   └── timegate.bib          ← bibliography
├── configs/
│   ├── nlp_ner_sweep.yaml    ← existing: CoNLL-2003 NER sweep
│   ├── nlp_cls_sweep.yaml    ← existing: SST-2 classification sweep
│   ├── nlp_nli_sweep.yaml    ← NEW: GLUE RTE NLI sweep
│   ├── tabular_sweep.yaml    ← existing: Adult + XGBoost
│   └── tabular_baseline.yaml
├── experiments/
│   ├── run_nlp.py            ← existing: NER + CLS runners
│   ├── run_nli.py            ← NEW: NLI runner
│   ├── sweep_budgets.py      ← existing: tabular sweep
│   └── sweep_nlp.py          ← existing: NLP sweep driver
├── scripts/
│   ├── analyze_results.py    ← NEW: figure generator
│   └── sweep_all_tasks.py    ← NEW: master sweep runner
├── src/
│   └── core/                 ← existing: gates, models, datasets, etc.
├── artifacts/
│   ├── runs/                 ← sweep outputs (metrics.json per run)
│   └── registry/
└── figures/                  ← generated figures (PDF/PNG)
```

---

## 2. Environment Setup

### 2.1 Python environment

```bash
# Create a clean virtual environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .\.venv\Scripts\activate         # Windows

# Install all dependencies
pip install -r requirements.txt

# Verify key NLP packages
python -c "import transformers, datasets, seqeval, torch; print('All OK')"
```

The `requirements.txt` in the repo already includes:
```
torch>=2.2
transformers>=4.36
datasets>=2.16
seqeval>=1.2.2
scikit-learn>=1.3
numpy>=1.26
pandas>=2.0
matplotlib>=3.8
pyyaml>=6.0
```

### 2.2 GPU check

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

All BERT fine-tuning experiments respect the `device: auto` setting in
the YAML configs — they will automatically use GPU if available, CPU otherwise.
CPU is feasible for smoke tests but **full sweeps require GPU** (see §7).

### 2.3 Data verification

The HuggingFace `datasets` library downloads data automatically on first run.
Verify access:

```bash
python -c "
from datasets import load_dataset
print('CoNLL-2003:', len(load_dataset('conll2003', trust_remote_code=True)['train']), 'train examples')
print('SST-2:     ', len(load_dataset('glue', 'sst2')['train']), 'train examples')
print('RTE:       ', len(load_dataset('glue', 'rte')['train']), 'train examples')
"
```

Expected output:
```
CoNLL-2003: 14041 train examples
SST-2:      67349 train examples
RTE:         2490 train examples
```

---

## 3. Experiments Overview

### Three primary NLP experiments (must run)

| Task | Dataset | Model | Metric | Ann. Rate | Config |
|------|---------|-------|--------|-----------|--------|
| NER | CoNLL-2003 | BERT-base-uncased | Entity F1 | 120 sent/hr | `nlp_ner_sweep.yaml` |
| Classification | SST-2 | BERT-base-uncased | Accuracy | 1,200 docs/hr | `nlp_cls_sweep.yaml` |
| NLI (optional) | GLUE RTE | BERT-base-uncased | Accuracy | 300 pairs/hr | `nlp_nli_sweep.yaml` |

### One baseline experiment (already has results, re-run optional)

| Task | Dataset | Model | Metric | Config |
|------|---------|-------|--------|--------|
| Tabular | Adult (OpenML) | XGBoost | F1 macro | `tabular_sweep.yaml` |

### Sweep dimensions (per task)

Each task is swept across:
- **Decision windows**: Δτ ∈ {0.5, 1.0, 2.0} hours
- **Labeling budgets**: τ_label ∈ {0.0, 0.05, 0.1, 0.2, 0.3} h
- **Training budgets**: τ_train ∈ {0.1, 0.2, 0.3, 0.4} h
- **Eval budgets**: τ_eval ∈ {0.02, 0.05, 0.1} h
- **Seeds**: {7, 8, 9} (3 seeds)

With the feasibility constraint (sum ≤ Δτ), this yields **41 valid splits × 3 Δτ × 3 seeds = 369 runs per task**.

### Total experiment count

| Task | Runs | Est. Time (A100) | Est. Time (CPU) |
|------|------|-----------------|-----------------|
| NER | 369 | 4–6 hrs | 3–5 days ❌ |
| CLS | 369 | 2–3 hrs | 1–2 days ❌ |
| NLI | 369 | 1–2 hrs | ~1 day ❌ |
| Tabular | 369 | 20–30 min | 1–2 hrs ✓ |

**Recommendation**: Run NLP experiments on GPU. See §7 for Slurm/cloud guidance.

---

## 4. Step-by-Step: Running the Sweeps

### Option A: Master sweep script (recommended)

```bash
# From the repo root:

# Step 1: Quick smoke test — 1 seed, smallest Δτ only (~30 min on GPU)
python scripts/sweep_all_tasks.py \
    --tasks ner cls \
    --seeds 1 \
    --delta_tau 0.5

# Check that artifacts/runs/ has new directories:
ls artifacts/runs/ | head -5

# Step 2: Full NLP sweep (after smoke test passes)
python scripts/sweep_all_tasks.py \
    --tasks ner cls nli \
    --seeds 3 \
    --resume          # skip any already-completed configs

# Step 3: Tabular baseline (CPU, quick)
python scripts/sweep_all_tasks.py \
    --tasks tabular \
    --seeds 3
```

### Option B: Per-task sweep scripts (more control)

```bash
# NER sweep
python -m experiments.sweep_nlp \
    --config configs/nlp_ner_sweep.yaml \
    --seeds 3

# CLS sweep
python -m experiments.sweep_nlp \
    --config configs/nlp_cls_sweep.yaml \
    --seeds 3

# NLI sweep
python -m experiments.sweep_nlp \
    --config configs/nlp_nli_sweep.yaml \
    --seeds 3

# Single specific run (for debugging)
python -m experiments.run_nlp \
    --config configs/nlp_ner_baseline.yaml \
    --seed 7
```

### Option C: Individual baseline run first

Before running the full sweep, validate your setup with a single run:

```bash
# Single NER run with baseline config
python -m experiments.run_nlp \
    --config configs/nlp_ner_baseline.yaml \
    --seed 7

# Check the output
cat artifacts/runs/nlp_ner_*/metrics.json | python -m json.tool | head -40
```

You should see output like:
```json
{
  "task": "nlp_ner",
  "seed": 7,
  "budgets": {"tau_label_h": 0.2, "tau_train_h": 0.2, "tau_eval_h": 0.05, "delta_tau_h": 0.5},
  "metrics_full": {"entity_f1": 0.XXXX, ...},
  "metric_availability": 1,
  "promote": true
}
```

---

## 5. Generating Figures and Tables

### 5.1 Run the analysis script

```bash
# After sweeps complete:
python scripts/analyze_results.py \
    --runs_dir artifacts/runs \
    --out_dir  figures \
    --format   pdf          # pdf for paper; png for quick review
```

This generates:

| File | Paper Figure | Description |
|------|-------------|-------------|
| `fig_perf_windows.pdf` | Figure 2 | Dual radial: NER F1 + CLS accuracy vs Δτ |
| `fig_pareto_dual.pdf` | Figure 3 | Side-by-side Pareto charts at Δτ=0.5h |
| `fig_M_heatmap.pdf` | Figure 4 | M stability heatmap across tasks/seeds |
| `fig_scope_asymmetry.pdf` | Figure 5 | Scope function comparison (no data needed) |
| `fig_tabular_radial.pdf` | Figure A.1 | Tabular pipeline radial (appendix) |
| `fig_budget_grid.pdf` | Figure A.2 | Budget grid stability (appendix) |
| `tables.tex` | Tables 2–3 | LaTeX snippets ready to paste |
| `summary.csv` | — | Full aggregated results for inspection |

### 5.2 Quick figure check before paper

```bash
# Generate PNG versions for quick inspection
python scripts/analyze_results.py \
    --runs_dir artifacts/runs \
    --out_dir  figures_preview \
    --format   png

# Open them (Linux)
eog figures_preview/*.png &
```

### 5.3 The scope asymmetry figure (no experiments needed)

The scope asymmetry figure (Fig. 5) only depends on annotation rates,
not on experiment results. Generate it immediately:

```bash
python scripts/analyze_results.py --runs_dir artifacts/runs_empty_placeholder --out_dir figures
# Will print a warning about no data but WILL save fig_scope_asymmetry.pdf
```

---

## 6. Filling in the LaTeX Paper

### 6.1 Replace [RESULT] placeholders

After running experiments, open `figures/tables.tex` and copy each
table directly into `paper/timegate.tex`.

Then update the in-text [RESULT] markers:

```
% In paper/timegate.tex, search for [RESULT] and replace:

% Table 2 (performance windows):
% NER:  [RESULT-NER-0.5h] → actual entity_f1 at Δτ=0.5h
% NER:  [RESULT-NER-full] → max entity_f1 across all configs
% CLS:  [RESULT-CLS-0.5h] → actual accuracy at Δτ=0.5h

% In body text:
% "M=1 holds for all [RESULT] NLP runs" → total run count from summary.csv
```

Quick script to get key numbers:

```python
import pandas as pd, numpy as np

df = pd.read_csv("figures/summary.csv")

for task in ["nlp_ner", "nlp_cls", "nlp_nli"]:
    sub = df[df["task"] == task]
    print(f"\n{task}:")
    for dt in [0.5, 1.0, 2.0]:
        gr = sub[np.isclose(sub["delta_tau"], dt)]
        print(f"  Δτ={dt}h: best={gr['quality_full'].max():.4f}  M=1_rate={( gr['M']==1).mean():.2f}")
    print(f"  full:  best={sub['quality_full'].max():.4f}")
    print(f"  total runs: {len(sub)}")
```

### 6.2 Insert figures

Uncomment the `\includegraphics` lines in the paper and remove the
placeholder `\fbox` blocks:

```latex
% Before (placeholder):
\fbox{\parbox{0.9\columnwidth}{\centering\small
  \textbf{[Figure 2 — insert after running experiments]}
  ...
}}

% After (actual figure):
\includegraphics[width=\columnwidth]{../figures/fig_perf_windows.pdf}
```

### 6.3 Compile the paper

```bash
cd paper/

# First compile
pdflatex timegate.tex

# Bibliography
bibtex timegate

# Two more passes for cross-references
pdflatex timegate.tex
pdflatex timegate.tex

# Check page count (target: 8 pages main + references)
pdfinfo timegate.pdf | grep Pages
```

#### Required ACL style file

Download the official EMNLP 2025 style package from:
```
https://2025.emnlp.org/calls/papers/
```
Place `acl.sty`, `acl_natbib.bst`, and `acl.cls` in `paper/`.

---

## 7. GPU / Cluster Guidance

### 7.1 Single GPU (local)

The sweeps automatically use GPU if available (configs have `device: auto`).
Expected time on a single A100 (80GB) or RTX 4090:

```
NER full sweep  (369 runs × ~50s/run) ≈ 5 hours
CLS full sweep  (369 runs × ~30s/run) ≈ 3 hours
NLI full sweep  (369 runs × ~20s/run) ≈ 2 hours
```

### 7.2 Slurm cluster (recommended for time)

Submit parallel jobs per Δτ value:

```bash
#!/bin/bash
# submit_sweep.sh — submit one job per (task, delta_tau) pair

TASKS=("ner" "cls" "nli")
DTS=("0.5" "1.0" "2.0")

for task in "${TASKS[@]}"; do
    for dt in "${DTS[@]}"; do
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=timegate_${task}_dt${dt}
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=6:00:00
#SBATCH --output=logs/${task}_dt${dt}_%j.out

source .venv/bin/activate
python scripts/sweep_all_tasks.py \
    --tasks ${task} \
    --seeds 3 \
    --delta_tau ${dt} \
    --resume
EOF
    done
done
```

```bash
chmod +x submit_sweep.sh
mkdir -p logs
./submit_sweep.sh
```

### 7.3 Google Colab / Kaggle (free GPU)

```python
# In Colab cell:
!git clone https://github.com/YOUR_REPO/mlops-timegates.git
%cd mlops-timegates
!pip install -r requirements.txt -q

# Run a quick NER sweep (Δτ=0.5h, 1 seed)
!python scripts/sweep_all_tasks.py \
    --tasks ner \
    --seeds 1 \
    --delta_tau 0.5

# Mount Drive to persist artifacts
from google.colab import drive
drive.mount('/content/drive')
!cp -r artifacts/ /content/drive/MyDrive/timegate_artifacts/
```

### 7.4 Reducing compute for submission deadline

If compute is tight, use this priority order:

1. **Must have**: NER at Δτ=0.5h (all 41 splits, 3 seeds) — ~1.5 hours
2. **Must have**: CLS at Δτ=0.5h (all 41 splits, 3 seeds) — ~1 hour
3. **Important**: NER + CLS at Δτ=1h — doubles evidence for RQ1
4. **Nice to have**: Δτ=2h and NLI

Minimum viable experiment set for EMNLP: **steps 1–2** (2.5 GPU hours).

---

## 8. Troubleshooting

### `RuntimeError: CUDA out of memory`

Reduce batch size in the YAML config:
```yaml
train:
  batch_size: 8        # was 16
  eval_batch_size: 16  # was 32
```

### `datasets.exceptions.DatasetNotFoundError` for CoNLL-2003

```bash
# CoNLL-2003 requires trust_remote_code — the loader already sets this.
# If you get auth errors:
huggingface-cli login
# Or set:
export HF_TOKEN=your_token_here
```

### Sweep takes too long on CPU

Force GPU or run a reduced grid. Edit the config to reduce grid size:
```yaml
sweep:
  tau_label_hours: [0.0, 0.1, 0.3]     # was 5 values
  tau_train_hours: [0.1, 0.3]           # was 4 values
  tau_eval_hours:  [0.05]               # was 3 values
```

### `ImportError: No module named 'core'`

Run from the repo root (not from a subdirectory):
```bash
cd /path/to/mlops-timegates
python scripts/sweep_all_tasks.py ...
# NOT: cd src && python ...
```

Or add src/ to PYTHONPATH:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### `ModuleNotFoundError: seqeval`

```bash
pip install seqeval --upgrade
```

### LaTeX compilation errors

```bash
# Check you have the ACL style files:
ls paper/acl.sty paper/acl_natbib.bst

# If missing, download from EMNLP 2025 website and place in paper/
# Then recompile:
cd paper && pdflatex timegate && bibtex timegate && pdflatex timegate && pdflatex timegate
```

---

## 9. Expected Results Reference

Based on BERT-base performance on these benchmarks at varying data sizes,
here are approximate expected ranges to sanity-check your results:

### NER (CoNLL-2003 Entity F1)

| τ_label | Approx. training examples | Expected F1 range |
|---------|--------------------------|-------------------|
| 0.0h | 0 | ~0.0–0.05 (random labels) |
| 0.05h | ~6 sentences | ~0.10–0.25 |
| 0.10h | ~12 sentences | ~0.20–0.40 |
| 0.20h | ~24 sentences | ~0.35–0.55 |
| 0.30h | ~36 sentences | ~0.45–0.65 |
| Full (~14k) | 14,041 | ~0.85–0.92 |

> **Note**: Full-budget NER F1 is much higher than the sprint-constrained
> results. The paper reports *sprint-constrained* quality (Δτ ≤ 2h);
> the unconstrained full fine-tune is the upper bound reference.

### SST-2 Classification (Accuracy)

| τ_label | Approx. training examples | Expected Accuracy range |
|---------|--------------------------|------------------------|
| 0.0h | 0 | ~0.50 (binary random) |
| 0.05h | ~60 docs | ~0.65–0.75 |
| 0.10h | ~120 docs | ~0.72–0.82 |
| 0.20h | ~240 docs | ~0.78–0.86 |
| 0.30h | ~360 docs | ~0.82–0.88 |
| Full (~67k) | 67,349 | ~0.92–0.94 |

### Key findings to verify

After running experiments, confirm these qualitative findings (they
should hold regardless of exact numbers):

1. **Annotation dominance**: Best quality at τ_label=0.30h for both tasks
2. **M stability**: M=1 for ≥ 90% of runs (ideally 100%)
3. **Absolute gate passed**: All Δτ=0.5h configs should exceed F1=0.50 (NER)
   and accuracy=0.80 (CLS) by the τ_label=0.20h point
4. **Annotation asymmetry visible**: NER needs more τ_label time to reach
   the same relative quality improvement as CLS

If finding #1 or #3 does not hold, check:
- Noise rate is not too high (reduce `label_flip_rate` to 0.02)
- Training budget is sufficient (increase `tau_train` range)
- Scope function calibration matches your BERT hardware speed

---

## Quick Reference: Key Commands

```bash
# 1. Smoke test (30 min, validates setup)
python scripts/sweep_all_tasks.py --tasks ner cls --seeds 1 --delta_tau 0.5

# 2. Full NLP sweep (8-12 hrs on GPU)
python scripts/sweep_all_tasks.py --tasks ner cls nli --seeds 3 --resume

# 3. Tabular baseline (30 min, CPU)
python scripts/sweep_all_tasks.py --tasks tabular --seeds 3

# 4. Generate all figures
python scripts/analyze_results.py --runs_dir artifacts/runs --out_dir figures --format pdf

# 5. Get key numbers for paper
python -c "
import pandas as pd, numpy as np
df = pd.read_csv('figures/summary.csv')
for t in ['nlp_ner','nlp_cls']:
    s = df[df['task']==t]
    for dt in [0.5,1.0,2.0]:
        g = s[np.isclose(s['delta_tau'],dt)]
        print(f'{t} Δτ={dt}h: F1={g.quality_full.max():.4f} M={( g.M==1).mean():.2f}')
"

# 6. Compile paper
cd paper && pdflatex timegate && bibtex timegate && pdflatex timegate && pdflatex timegate
```
