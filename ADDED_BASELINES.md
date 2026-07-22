# Added baselines: prediction-powered, anytime-valid, and stratified gates

This revision adds three promotion-gate baseline families plus a GPU-free
synthetic-pool generator so the statistical comparisons can run post-hoc on
completed cycle pools.

## New gates

| Module | Gate | What it adds | Label cost |
|---|---|---|---|
| `src/core/confidence_sequence.py` | `ConfSeqGate` | Anytime-valid confidence sequence for Bernoulli accuracy under optional stopping. | elastic |
| `src/core/ppi_gate.py` | `PPIGate` | Prediction-powered estimator using a pool-wide confidence proxy plus a labeled slice. | fixed |
| `src/core/stratified_gate.py` | `StratifiedGate` | Stratified fixed-budget estimator with proportional or Neyman allocation. | fixed |

`scripts/baseline_comparison.py` now runs `conf-seq`, `ppi++`, and
`stratified` automatically when the cycle record includes a `scores` array.
Prediction-only pools still run; the proxy-dependent baselines are skipped.

## Synthetic driver

Use `scripts/synthetic_pools.py` to generate JSONL pools with
`predictions`, `labels`, `scores`, `theta`, and `cycle_seed`. The `scores`
field acts as the per-example confidence proxy used by PPI and stratified
sampling.

```bash
python scripts/synthetic_pools.py \
  --out artifacts/synth/pool_theta85.jsonl \
  --n-cycles 100 --n-val 1000 --theta 0.85 --mode 0.88 --calibration 0.9
```

Then run:

```bash
python - <<'PY'
import sys; sys.path.insert(0, "scripts")
from baseline_comparison import load_cycles_jsonl, run_all_gates, summarize
cycles = load_cycles_jsonl("artifacts/synth/pool_theta85.jsonl")
print(summarize(run_all_gates(cycles, fraction=0.05)).to_string(index=False))
PY
```
