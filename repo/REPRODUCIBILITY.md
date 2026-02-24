# Reproducibility Notes

- Set seeds via `--seed` (NumPy, PyTorch, scikit‑learn).
- Each run saves `config.resolved.yaml` and `run_info.json` to its output folder.
- Metric‑availability is estimated by recomputing accept/hold on evaluation slices at 30%, 60%, 100% coverage.
