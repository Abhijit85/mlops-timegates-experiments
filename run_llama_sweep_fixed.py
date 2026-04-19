"""
run_llama_sweep_fixed.py - LLaMA-3.1-8B-Instruct + QLoRA sweep for TIMEGATE

FIXES vs. original run_llama_sweep.py:
  FIX-1: bf16=True instead of fp16=True (critical for 4-bit QLoRA)
  FIX-2: prepare_model_for_kbit_training() before get_peft_model()
          (enables gradient flow through quantized backbone)
  FIX-3: optim="paged_adamw_8bit" (standard QLoRA optimizer)
  FIX-4: max_steps capped at num_epochs * steps_per_epoch (no overfit)
  FIX-5: warmup_ratio=0.20 (more warmup for newly initialized score head)
  FIX-6: per_device_train_batch_size=8 (more stable with tiny datasets)
  FIX-7: gradient_accumulation_steps=2 (effective batch = 16)
  FIX-8: Delete old runs before restarting (they will be skipped otherwise)

Usage:
  # Delete old broken runs first:
  rm -rf artifacts/runs_llama/

  # Dry run (no GPU):
  CUDA_VISIBLE_DEVICES=5 .venv/bin/python run_llama_sweep_fixed.py --dry_run

  # Real run:
  CUDA_VISIBLE_DEVICES=5 .venv/bin/python run_llama_sweep_fixed.py

  # Analyse results after completion:
  .venv/bin/python run_llama_sweep_fixed.py --analyse
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


MODEL_NAME = (
    "/mnt/shared/shared_hf_home/hub/models--meta-llama--Llama-3.1-8B-Instruct/"
    "local_models/Llama-3.1-8B-Instruct"
)
TASK = "sst2"
DELTA_TAU = 2.0
GATE_THRESH = 0.80
SEEDS = [7, 8, 9]
EVAL_SLICES = [0.10, 0.30, 0.60, 1.00]

# Standard QLoRA recipe (Dettmers et al. 2024)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODS = ["q_proj", "v_proj", "k_proj", "o_proj"]

# Annotation simulation - same scope function as BERT CLS
LAMBDA_CLS = 1200
NOISE_RATE = 0.03
TAU_EVAL = 0.10

# Training caps to prevent overfitting on tiny datasets
MAX_EPOCHS = 10

# Budget grid (same as BERT CLS feasibility constraint)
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
    import random

    rng = random.Random(seed)
    n_examples = min(int(lambda_rate * tau_label), len(dataset))
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    subset = dataset.select(indices[:n_examples])

    def maybe_flip(example):
        if rng.random() < noise_rate:
            example["label"] = 1 - example["label"]
        return example

    return subset.map(maybe_flip)


def load_model_and_tokenizer():
    """Load LLaMA-3.1-8B-Instruct in 4-bit with LoRA, QLoRA-correct setup."""
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODS,
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return tokenizer, model


def compute_M(trainer, val_ds_tok, slices, threshold):
    """Return (M, full_acc, decisions). M=1 if all slices match full decision."""
    full_pred = trainer.predict(val_ds_tok)
    full_acc = float((full_pred.predictions.argmax(-1) == full_pred.label_ids).mean())
    full_gate = int(full_acc >= threshold)

    decisions = [full_gate]
    for frac in slices[:-1]:
        n_examples = max(1, int(frac * len(val_ds_tok)))
        subset = val_ds_tok.select(range(n_examples))
        pred = trainer.predict(subset)
        acc = float((pred.predictions.argmax(-1) == pred.label_ids).mean())
        decisions.append(int(acc >= threshold))

    M_signal = int(len(set(decisions)) == 1)
    return M_signal, full_acc, decisions


def run_sweep(dry_run: bool = False):
    out_root = Path("artifacts/runs_llama")
    out_root.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("glue", TASK)
    val_ds = ds["validation"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tokenize(example):
        return tokenizer(example["sentence"], truncation=True, max_length=128, padding=False)

    val_tok = val_ds.map(tokenize, batched=True, remove_columns=["sentence", "idx"])
    val_tok = val_tok.rename_column("label", "labels")
    val_tok.set_format("torch")

    results = []

    for (tau_label, tau_train), seed in itertools.product(BUDGET_GRID, SEEDS):
        run_id = f"llama_cls_tl{tau_label}_tt{tau_train}_s{seed}"
        out_path = out_root / run_id / "metrics.json"

        if out_path.exists():
            print(f"[SKIP] {run_id}")
            with open(out_path, "r", encoding="utf-8") as handle:
                results.append(json.load(handle))
            continue

        n_labeled = int(LAMBDA_CLS * tau_label)
        print(f"\n[RUN] {run_id}  tl={tau_label}h  n={n_labeled}  tt={tau_train}h  seed={seed}")

        if dry_run:
            print(f"  -> Would train {n_labeled} docs for {tau_train}h")
            continue

        started = time.time()

        train_subset = simulate_annotation(ds["train"], tau_label, LAMBDA_CLS, NOISE_RATE, seed)
        train_tok = train_subset.map(tokenize, batched=True, remove_columns=["sentence", "idx"])
        train_tok = train_tok.rename_column("label", "labels")
        train_tok.set_format("torch")

        steps_per_epoch = max(1, math.ceil(len(train_tok) / 8))
        max_by_time = max(1, int(tau_train * 3600 / 5))
        max_by_epochs = MAX_EPOCHS * steps_per_epoch
        max_steps = min(max_by_time, max_by_epochs)

        print(
            f"  steps_per_epoch={steps_per_epoch}  "
            f"max_by_time={max_by_time}  "
            f"max_by_epochs={max_by_epochs}  "
            f"-> max_steps={max_steps}"
        )

        _, model = load_model_and_tokenizer()

        args = TrainingArguments(
            output_dir=str(out_root / run_id),
            max_steps=max_steps,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            optim="paged_adamw_8bit",
            bf16=True,
            fp16=False,
            warmup_ratio=0.20,
            lr_scheduler_type="cosine",
            logging_steps=max(1, max_steps // 10),
            save_strategy="no",
            seed=seed,
            report_to="none",
            remove_unused_columns=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            data_collator=DataCollatorWithPadding(tokenizer, padding=True),
        )
        trainer.train()

        M_signal, acc_full, decisions = compute_M(trainer, val_tok, EVAL_SLICES, GATE_THRESH)

        elapsed = time.time() - started
        metrics = {
            "run_id": run_id,
            "task": "llm_cls",
            "model": "LLaMA-3.1-8B-Instruct+LoRA",
            "seed": seed,
            "tau_label": tau_label,
            "tau_train": tau_train,
            "tau_eval": TAU_EVAL,
            "delta_tau": DELTA_TAU,
            "n_train_labeled": n_labeled,
            "max_steps_used": max_steps,
            "metrics_full": {"accuracy": acc_full},
            "metric_availability": M_signal,
            "slice_decisions": decisions,
            "elapsed_sec": elapsed,
            "timestamp": datetime.now().isoformat(),
        }
        (out_root / run_id).mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        print(f"  -> acc={acc_full:.4f}  M={M_signal}  t={elapsed:.0f}s")
        results.append(metrics)

        del model, trainer
        torch.cuda.empty_cache()

    return results


def analyse():
    import glob

    files = glob.glob("artifacts/runs_llama/*/metrics.json")
    if not files:
        print("No results found. Run the sweep first.")
        return

    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            rows.append(json.load(handle))
    trained = [row for row in rows if row["n_train_labeled"] > 0]

    by_tau_label = defaultdict(list)
    for row in trained:
        by_tau_label[row["tau_label"]].append(row["metrics_full"]["accuracy"])

    print("\nLLaMA-3.1-8B+LoRA Pareto - SST-2 (delta_tau=2h)")
    print(f"{'tau_label':>10}  {'n_docs':>7}  {'best_acc':>9}  {'mean_acc':>9}  {'n_runs':>7}")
    for tau_label in sorted(by_tau_label):
        accuracies = by_tau_label[tau_label]
        n_docs = int(LAMBDA_CLS * tau_label)
        print(
            f"{tau_label:>10.2f}h  {n_docs:>7d}  "
            f"{max(accuracies):>9.4f}  {sum(accuracies) / len(accuracies):>9.4f}  "
            f"{len(accuracies):>7}"
        )

    M_one = sum(1 for row in trained if row["metric_availability"] == 1)
    print(f"\nM=1 rate (trained runs): {M_one}/{len(trained)} ({M_one / len(trained):.1%})")

    print("\nBERT-base (from paper):  best_acc=0.829 at tau_label=0.20h+")
    print(f"LLaMA+LoRA best:         {max(max(values) for values in by_tau_label.values()):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args()

    if args.analyse:
        analyse()
    else:
        run_sweep(dry_run=args.dry_run)
