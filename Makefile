PY=python

setup:
	$(PY) -V
	pip install -r requirements.txt

tabular:
	$(PY) -m experiments.run_experiment --config configs/tabular_baseline.yaml --seed 7

vision:
	$(PY) -m experiments.run_experiment --config configs/vision_baseline.yaml --seed 7

sweep:
	$(PY) -m experiments.sweep_budgets --config configs/tabular_sweep.yaml --seeds 3

pareto:
	$(PY) -m experiments.pareto --runs_dir artifacts/runs --out_csv artifacts/pareto.csv

# ── NLP targets ──────────────────────────────────────────────────────
nlp-ner:
	$(PY) -m experiments.run_nlp --config configs/nlp_ner_baseline.yaml --seed 7

nlp-cls:
	$(PY) -m experiments.run_nlp --config configs/nlp_cls_baseline.yaml --seed 7

nlp-ner-sweep:
	$(PY) -m experiments.sweep_nlp --config configs/nlp_ner_sweep.yaml --seeds 3

nlp-cls-sweep:
	$(PY) -m experiments.sweep_nlp --config configs/nlp_cls_sweep.yaml --seeds 3

nlp-all: nlp-ner-sweep nlp-cls-sweep pareto

# ── VOC targets ──────────────────────────────────────────────────────
voc-det:
	$(PY) -m experiments.run_voc --config configs/voc_detection_baseline.yaml --seed 7

voc-seg:
	$(PY) -m experiments.run_voc --config configs/voc_segmentation_baseline.yaml --seed 7
