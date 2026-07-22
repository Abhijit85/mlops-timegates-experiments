# TimeGate — Experiment Status & Honest Framing (updated 2026-07-20, v3)

Companion to `TimeGate_ICLR_framing_memo.md`. Updated after the Hate multi-seed
theta sweep closed the remaining cheap post-hoc gap. Read this before the next
experiment pass.

## Headline update (changed since v1)

The v1 fear ("all real pools are trivial, PPI never separates") is **partly
resolved**: under a theta sweep, **AG News and TweetEval-Skewed do separate**
(though AG News is within seed noise), while **TweetEval-Hate is a robust safety
negative**: PPI is worse and less safe there. The paper is no longer empirically
empty, but the contribution is a characterization result, not a dominance claim.

## Repo state (branch `add-efficient-eval-baselines`, local commits)

Gates: `src/core/{ppi_gate,confidence_sequence,stratified_gate}.py`.
Scripts: `synthetic_pools.py`, `calibration_sweep*.py`, `temperature_sweep.py`,
`hard_cycle_recut.py` (`--fraction-sweep`), `theta_sweep.py`, `make_figures.py`
(`--theta-csv`), **`summarize_theta_sweeps.py`**, **`proxy_diagnostic.py`**.
All post-hoc (no retraining). CS = beta-mixture; cite Howard 2021 + Kaufmann &
Koolen 2021, NOT Waudby-Smith/Ramdas.

## Real-data theta-sweep results

### Hardest single theta (FRAGILE stat; do not headline)

36 cycles per pool, so agreements are counts/36. Deployed theta: AG News 0.90,
TweetEval 0.70.

| Dataset | Hard theta | Oracle promote | timegate | ppi++ | Δagree | timegate silent | ppi++ silent |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG News | 0.948 | 0.444 | 26/36 | 28/36 | +2 cyc | 3/36 | 3/36 |
| TweetEval-Skewed | 0.671 | 0.500 | 21/36 | 28/36 | +7 cyc | 6/36 | 3/36 |
| TweetEval-Hate | 0.778 | 0.472 | 23/36 | **19/36** | **−4 cyc** | 0/36 | **7/36** |

Read: Skewed = clean PPI win (+7 cyc, safer). AG News = marginal (+2 cyc, within
likely seed noise). Hate = PPI loss and actively unsafe (7 silent mispromotes vs 0).

### Hard-region average (oracle promote in [0.35, 0.65]; robust stat)

5 seeds for every dataset. Gap = `ppi++ - timegate`.

| Dataset | Hard theta range | Dist. to deployed θ | Δagreement | Δsilent mispromote |
|---|---:|---:|---:|---:|
| AG News | 0.946–0.948 | 0.046 | `+0.000 ± 0.062` | `+0.028 ± 0.047` |
| TweetEval-Skewed | 0.671–0.680 | 0.021 | `+0.181 ± 0.095` | `−0.097 ± 0.117` |
| TweetEval-Hate | 0.771–0.778 | 0.071 | `+0.000 ± 0.091` | `+0.153 ± 0.055` |

Read: Skewed is the only robust positive PPI case on the current real pools.
AG News is a null. Hate is a real safety-negative result: the silent-mispromote
loss is about 2.8 standard deviations from zero.

## How to report it honestly

1. Report the **hard-region-averaged** gap (oracle promote in [0.35,0.65]) with
   multi-seed std, via `summarize_theta_sweeps.py`, not the single hardest-θ
   row. A gap smaller than its sigma is within noise — say so.
2. Rank evidence by **distance of the hard region to the deployed theta**. AG News
   hard-theta 0.948 is near its deployed 0.90 → credible operating point (small
   gap but legitimate). Skewed hard region ~0.67 sits just below deployed 0.70,
   i.e. the model barely meets SLA — legitimate but note it. Report distance in
   the table.
3. `proxy_diagnostic.py` is still worth reporting, but **it does not explain the
   real-data ordering**. The pooled proxy metrics rank AG News best, Hate second,
   Skewed worst, whereas the PPI-gap ordering is Skewed positive, AG News null,
   Hate negative. That means the current real evidence supports the narrower
   claim "estimation quality does not cleanly transfer to decision quality,"
   not the stronger claim "PPI helps iff the proxy is informative."

## Framing that survives review

Theory-forward: the §7 crossover theory is the contribution; the theta sweep is
its empirical companion ("rule choice is irrelevant when theta is far from the
accuracy distribution, decisive as it approaches"). The real-data result is that
PPI is mixed: one positive dataset, one null, one safety-negative. That is still
useful because it sharpens the decision-vs-estimation distinction. NOT "we beat
the modern baselines on 3 datasets."

## Remaining runs

Cheap post-hoc queue is **fully cleared**: theta sweeps, AG News/Skewed/Hate
multi-seed runs, band sensitivity [band=0.05 is the pre-registered choice:
27/36 hard cycles; 0.03 too few, ≥0.07 includes all], summary table, and proxy
diagnostic are all done.

Still pending — need inference/training, for strong (vs plain) accept:
1. High-hold / drift workload where the training-skip channel fires (demonstrate
   sustainability, not assert; currently all gains are evaluation-side).
2. A second shift type beyond gradual drift.
3. Multiclass crossover (extend §7 beyond binary/top-class).

Also: related-work must still cite+contrast PPRM (arXiv 2602.02229) and scaled
active testing (arXiv 2508.09093).

## Expectation setting

With Skewed's positive result, AG News's null at a realistic theta, and Hate's
robust safety-negative result, the honest paper is a **theory-plus-characterization**
paper. It is not a SOTA-beating result; the contribution is the crossover
characterization and the empirical demonstration that estimation-side gains do
not reliably transfer to promotion decisions.

## Settled paper text

CS paragraph + bib (Howard 2021 49(2):1055–1080; Kaufmann & Koolen JMLR 22(246):1–44;
Lai 1976 4(2):265–280) in the prior turn / framing memo.
