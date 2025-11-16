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
