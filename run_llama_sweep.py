"""
LLaMA-3.1-8B + LoRA sweep for TIMEGATE paper.

Task: SST-2 sentiment classification
Goal: show annotation dominates Pareto frontier for LLaMA
      (same finding as BERT)

Run on GPU machine:
  python3 run_llama_sweep.py --dry_run
  python3 run_llama_sweep.py

Requirements:
  pip install transformers peft accelerate bitsandbytes datasets seqeval
  This server uses a local cached Llama-3.1-8B-Instruct model path by default.
  Hugging Face login is only needed if you switch back to a gated Hub model ID.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# Config
# Default to the shared local cache on this server to avoid Hub auth/downloads.
MODEL_NAME = str(
    Path("/mnt/shared/shared_hf_home/hub")
    / "models--meta-llama--Llama-3.1-8B-Instruct"
    / "local_models"
    / "Llama-3.1-8B-Instruct"
)
TASK = "sst2"
DELTA_TAU = 2.0
GATE_THRESH = 0.80
SEEDS = [7, 8, 9]
EVAL_SLICES = [0.10, 0.30, 0.60, 1.00]

# LoRA hyperparameters
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODS = ["q_proj", "v_proj", "k_proj", "o_proj"]

# Annotation simulation
LAMBDA_CLS = 1200
NOISE_RATE = 0.03

# Budget grid
TAU_EVAL = 0.1
BUDGET_GRID = [
    (tau_label, tau_train)
    for tau_label in [0.05, 0.10, 0.20, 0.50, 1.00]
    for tau_train in [0.50, 1.00, 1.50]
    if tau_label + tau_train + TAU_EVAL <= DELTA_TAU
]

print(
    f"Budget grid: {len(BUDGET_GRID)} configs x {len(SEEDS)} seeds = "
    f"{len(BUDGET_GRID) * len(SEEDS)} runs"
)


def simulate_annotation(dataset, tau_label, lambda_rate, noise_rate, seed):
    """Reveal tau_label hours of annotation from dataset."""
    import random

    rng = random.Random(seed)
    n_available = int(lambda_rate * tau_label)
    n_available = min(n_available, len(dataset))
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    selected = indices[:n_available]
    subset = dataset.select(selected)

    def flip_label(example):
        if rng.random() < noise_rate:
            example["label"] = 1 - example["label"]
        return example

    return subset.map(flip_label)


def load_lora_model(model_name):
    """Load the quantized base model and attach LoRA adapters."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODS,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return tokenizer, model


def compute_M_signal(trainer, val_dataset, eval_slices, gate_thresh):
    """Return M=1 when all slice decisions match the full-data decision."""
    decisions = []
    for frac in eval_slices:
        n_examples = max(1, int(frac * len(val_dataset)))
        slice_ds = val_dataset.select(range(n_examples))
        result = trainer.predict(slice_ds)
        preds = result.predictions.argmax(-1)
        acc = (preds == result.label_ids).mean()
        decisions.append(int(acc >= gate_thresh))
    return int(len(set(decisions)) == 1), decisions


def run_sweep(dry_run: bool = False):
    out_dir = Path("artifacts/runs_llama")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("glue", TASK)
    val_ds = ds["validation"]

    if not dry_run:
        tokenizer, _ = load_lora_model(MODEL_NAME)
    else:
        tokenizer = None
        print("[DRY RUN] Skipping model load")

    results = []

    for (tau_label, tau_train), seed in itertools.product(BUDGET_GRID, SEEDS):
        run_id = f"llama_cls_tl{tau_label}_tt{tau_train}_s{seed}"
        out_path = out_dir / run_id / "metrics.json"
        if out_path.exists():
            print(f"[SKIP] {run_id}")
            with open(out_path, "r", encoding="utf-8") as handle:
                results.append(json.load(handle))
            continue

        print(f"\n[RUN] {run_id}  (tl={tau_label}h, tt={tau_train}h, seed={seed})")
        if dry_run:
            print(f"  -> Would annotate {int(LAMBDA_CLS * tau_label)} docs, train {tau_train}h")
            continue

        started = time.time()
        n_labeled = int(LAMBDA_CLS * tau_label)
        train_subset = simulate_annotation(ds["train"], tau_label, LAMBDA_CLS, NOISE_RATE, seed)

        def tokenize(example):
            return tokenizer(example["sentence"], truncation=True, max_length=128)

        train_tok = train_subset.map(
            tokenize,
            batched=True,
            remove_columns=[col for col in train_subset.column_names if col != "label"],
        )
        val_tok = val_ds.map(
            tokenize,
            batched=True,
            remove_columns=[col for col in val_ds.column_names if col != "label"],
        )

        _, model = load_lora_model(MODEL_NAME)

        # Rough heuristic: ~4 s per step on an A100 for this setup.
        max_steps = max(1, int(tau_train * 3600 / 4))
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        args = TrainingArguments(
            output_dir=str(out_dir / run_id),
            max_steps=max_steps,
            per_device_train_batch_size=16,
            learning_rate=2e-4,
            warmup_ratio=0.1,
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=50,
            seed=seed,
            report_to="none",
            remove_unused_columns=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        trainer.train()

        full_result = trainer.predict(val_tok)
        preds = full_result.predictions.argmax(-1)
        accuracy_full = float((preds == full_result.label_ids).mean())

        M_signal, slice_decisions = compute_M_signal(trainer, val_tok, EVAL_SLICES, GATE_THRESH)

        elapsed = time.time() - started
        metrics = {
            "run_id": run_id,
            "task": "llm_cls",
            "model": MODEL_NAME,
            "method": "LoRA",
            "seed": seed,
            "tau_label": tau_label,
            "tau_train": tau_train,
            "tau_eval": TAU_EVAL,
            "delta_tau": DELTA_TAU,
            "n_train_labeled": n_labeled,
            "metrics_full": {"accuracy": accuracy_full},
            "metric_availability": M_signal,
            "slice_decisions": slice_decisions,
            "elapsed_sec": elapsed,
            "timestamp": datetime.now().isoformat(),
        }
        (out_dir / run_id).mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        print(f"  acc={accuracy_full:.4f}  M={M_signal}  t={elapsed:.0f}s")
        results.append(metrics)

    return results


def analyse_results(runs_dir: str = "artifacts/runs_llama"):
    """Print a simple Pareto summary of completed runs."""
    import glob

    files = glob.glob(f"{runs_dir}/*/metrics.json")
    if not files:
        print("No results yet. Run the sweep first.")
        return

    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            rows.append(json.load(handle))

    by_tau_label = defaultdict(list)
    for row in rows:
        if row.get("n_train_labeled", 0) > 0:
            by_tau_label[row["tau_label"]].append(row["metrics_full"].get("accuracy", 0))

    print("\nLLaMA-LoRA Pareto (SST-2, delta_tau=2h):")
    print(f"{'tau_label':>10}  {'n_docs':>7}  {'best_acc':>9}  {'mean_acc':>9}")
    for tau_label in sorted(by_tau_label):
        accuracies = by_tau_label[tau_label]
        n_docs = int(1200 * tau_label)
        print(
            f"{tau_label:>10.2f}h  {n_docs:>7d}  "
            f"{max(accuracies):>9.4f}  {sum(accuracies) / len(accuracies):>9.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args()

    if args.analyse:
        analyse_results()
    else:
        run_sweep(dry_run=args.dry_run)
