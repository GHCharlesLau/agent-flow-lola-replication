"""
03_pure_llm_finetune.py — LoRA fine-tuning of DeepSeek model for CTR prediction.

Task 3.4: Fine-tune deepseek-llm-7b-chat with LoRA (r=4, dropout=0.3, W_Q and W_V).
Uses QLoRA (4-bit) for RTX 3090 24GB.
Evaluates best-arm identification accuracy.

Supports checkpoint/resume for both training and inference.
"""
import sys, os, json, re, time, glob
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
PROJECT_ROOT = setup.PROJECT_ROOT
DATA_PROCESSED = setup.DATA_PROCESSED
OUTPUT_TABLES = setup.OUTPUT_TABLES
MODELS_DIR = setup.MODELS_DIR
SEED = setup.SEED
set_seed = setup.set_seed
set_seed()

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

HF_TOKEN = os.environ.get("HF_TOKEN")


def best_arm_accuracy(predictions_df):
    df = predictions_df.copy()
    df["CTR"] = pd.to_numeric(df["CTR"], errors="coerce")
    df["predicted_CTR"] = pd.to_numeric(df["predicted_CTR"], errors="coerce")
    df = df.dropna(subset=["CTR", "predicted_CTR"])
    correct = 0
    total = 0
    for test_id, group in df.groupby("test_id"):
        if len(group) < 2:
            continue
        best_actual = group.loc[group["CTR"].idxmax(), "headline"]
        best_predicted = group.loc[group["predicted_CTR"].idxmax(), "headline"]
        if best_actual == best_predicted:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0, correct, total


# ── Load data ──────────────────────────────────────────────────────
print("Loading data...")
train_df = pd.read_csv(os.path.join(DATA_PROCESSED, "train.csv"))
val_df = pd.read_csv(os.path.join(DATA_PROCESSED, "val.csv"))
test_df = pd.read_csv(os.path.join(DATA_PROCESSED, "test.csv"))

print(f"  Train: {len(train_df):,} packages")
print(f"  Val:   {len(val_df):,} packages")
print(f"  Test:  {len(test_df):,} packages")
print(f"  CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

overall_start = time.time()


# ── Model: deepseek-llm-7b-chat ───────────────────────────────────
MODEL_NAME = "deepseek-ai/deepseek-llm-7b-chat"
print(f"\nLoading model: {MODEL_NAME}")

# Detect GPU and choose quantization strategy
USE_4BIT = True  # Set False on A100 (80GB) to skip QLoRA for full bf16 speed
if torch.cuda.is_available():
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    if gpu_mem >= 60:
        USE_4BIT = False
        print(f"  Detected {gpu_mem:.0f}GB GPU — using full bf16 (no QLoRA)")

if USE_4BIT:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
else:
    bnb_config = None

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_kwargs = dict(
    device_map="auto",
    trust_remote_code=True,
    token=HF_TOKEN,
    torch_dtype=torch.bfloat16,
)
if bnb_config is not None:
    model_kwargs["quantization_config"] = bnb_config

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)

print(f"  Model loaded. Dtype: {model.dtype}")


# ── LoRA config (paper: r=4, dropout=0.3, W_Q and W_V) ────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4,
    lora_alpha=16,
    lora_dropout=0.3,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)

# Suppress torchao import if version is incompatible
import peft.import_utils as _peft_iu
_peft_iu.is_torchao_available = lambda: False
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# ── Dataset ────────────────────────────────────────────────────────
class CTRDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=128):
        self.headlines = df["headline"].tolist()
        self.ctrs = df["CTR"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.headlines)

    def __getitem__(self, idx):
        headline = self.headlines[idx]
        ctr = self.ctrs[idx]

        prompt = f"Predict the click-through rate for this headline:\n\nHeadline: {headline}\n\nCTR:"
        ctr_text = f" {ctr:.6f}"
        full_text = prompt + ctr_text

        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Labels: -100 for prompt tokens, actual tokens for CTR output
        prompt_encoding = self.tokenizer(
            prompt, max_length=self.max_length, truncation=True,
            add_special_tokens=True,
        )
        prompt_len = len(prompt_encoding["input_ids"])
        labels = input_ids.clone()
        # Mask prompt tokens so loss is only computed on the CTR output
        labels[:min(prompt_len, self.max_length)] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


print("\nPreparing datasets...")
train_dataset = CTRDataset(train_df, tokenizer)
val_dataset = CTRDataset(val_df, tokenizer)
print(f"  Train samples: {len(train_dataset)}")
print(f"  Val samples: {len(val_dataset)}")


# ── Training (paper: 10 epochs, LR linear 2e-5 -> 0) ─────────────
# Auto-tune hyperparams based on available GPU memory
_use_grad_ckpt = USE_4BIT  # Only needed when memory-constrained
_batch_size = 16 if not USE_4BIT else 4
_grad_accum = max(1, 16 // _batch_size)

print(f"  Training config: batch={_batch_size}, grad_accum={_grad_accum}, "
      f"grad_ckpt={_use_grad_ckpt}, 4bit={USE_4BIT}")

training_args = TrainingArguments(
    output_dir=os.path.join(MODELS_DIR, "deepseek_lora_ctr"),
    num_train_epochs=10,
    per_device_train_batch_size=_batch_size,
    per_device_eval_batch_size=_batch_size * 2,
    gradient_accumulation_steps=_grad_accum,
    learning_rate=2e-5,
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    weight_decay=0.01,
    logging_steps=100,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    bf16=True,
    gradient_checkpointing=_use_grad_ckpt,
    seed=SEED,
    report_to="none",
)

# NOTE: torch.compile() is NOT compatible with DeepSeek's trust_remote_code=True
# custom model code — it corrupts the forward signature, causing Trainer to see
# garbled parameter names (args, kwargs, label_ids, label) and drop all inputs.
# Skip torch.compile() for models loaded with trust_remote_code=True.

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# Detect latest training checkpoint for resume
model_output_dir = os.path.join(MODELS_DIR, "deepseek_lora_ctr")
checkpoint_dirs = sorted(
    glob.glob(os.path.join(model_output_dir, "checkpoint-*")),
    key=lambda x: int(x.split("-")[-1])
)

print("\nStarting fine-tuning...")
train_start = time.time()
if checkpoint_dirs:
    latest_ckpt = checkpoint_dirs[-1]
    print(f"  [Resume] Found training checkpoint: {latest_ckpt}")
    trainer.train(resume_from_checkpoint=latest_ckpt)
else:
    print("  No training checkpoint found, starting from scratch.")
    trainer.train()

print(f"  Training completed in {time.time() - train_start:.1f}s ({(time.time() - train_start)/60:.1f}m)")

# Save
model.save_pretrained(model_output_dir)
tokenizer.save_pretrained(model_output_dir)
print(f"Model saved to {model_output_dir}")


# ── Inference ──────────────────────────────────────────────────────
def predict_ctr_headline(headline, model, tokenizer, max_length=256):
    prompt = f"Predict the click-through rate for this headline:\n\nHeadline: {headline}\n\nCTR:"

    inputs = tokenizer(prompt, return_tensors="pt", max_length=max_length,
                       truncation=True, padding=True).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()

    try:
        match = re.search(r"[-+]?\d*\.?\d+", response)
        if match:
            pred = float(match.group())
            if pred > 1:
                pred = pred / 100.0
            return max(0.0, min(pred, 0.1))
    except ValueError:
        pass

    return 0.01


print("\nEvaluating fine-tuned model on test set...")

checkpoint_path = os.path.join(DATA_PROCESSED, "checkpoint_finetune_test_preds.csv")

# ── Resume from checkpoint ──
completed_preds = []
completed_rows = set()  # track by (test_id, headline) to handle duplicates
if os.path.exists(checkpoint_path):
    existing = pd.read_csv(checkpoint_path)
    for _, row in existing.iterrows():
        completed_preds.append(row.to_dict())
        completed_rows.add((row["test_id"], row["headline"]))
    print(f"  [Resume] Found {len(completed_preds)} completed predictions in checkpoint")

all_rows = [(row["test_id"], row["headline"]) for _, row in test_df.iterrows()]
remaining_rows = [(tid, h) for tid, h in all_rows if (tid, h) not in completed_rows]
print(f"  [Progress] {len(completed_rows)}/{len(all_rows)} done, {len(remaining_rows)} remaining")

if remaining_rows:
    infer_start = time.time()

    pbar = tqdm(remaining_rows, desc="Inference", ncols=100)
    for i, (test_id, headline) in enumerate(pbar):
        pred = predict_ctr_headline(headline, model, tokenizer)
        # Get CTR from test_df directly via iloc on the matching row
        mask = (test_df["test_id"] == test_id) & (test_df["headline"] == headline)
        ctr_val = test_df.loc[mask, "CTR"].iloc[0]
        completed_preds.append({
            "test_id": test_id,
            "headline": headline,
            "CTR": float(ctr_val),
            "predicted_CTR": pred,
        })

        # Save checkpoint every 20 rows
        if (i + 1) % 20 == 0:
            pd.DataFrame(completed_preds).to_csv(checkpoint_path, index=False)

        # Progress bar with ETA
        elapsed = time.time() - infer_start
        avg_time = elapsed / (i + 1)
        eta = avg_time * (len(remaining_rows) - i - 1)
        pbar.set_postfix_str(f"{i+1}/{len(remaining_rows)} | ETA {eta/60:.1f}m")

    # Final save
    pd.DataFrame(completed_preds).to_csv(checkpoint_path, index=False)
    print(f"  Inference completed in {time.time() - infer_start:.1f}s ({(time.time() - infer_start)/60:.1f}m)")
else:
    print("  All predictions already completed, skipping inference.")

test_pred_df = pd.DataFrame(completed_preds)

# Recover ground truth CTR from original test.csv (checkpoint CTR may be
# corrupted due to duplicate (test_id, headline) keys; use mean for ties)
test_pred_df = test_pred_df.drop(columns=["CTR"], errors="ignore")
ctr_lookup = test_df.groupby(["test_id", "headline"], as_index=False)["CTR"].mean()
test_pred_df = test_pred_df.merge(ctr_lookup, on=["test_id", "headline"], how="left")

acc, correct, total = best_arm_accuracy(test_pred_df)
print(f"\nLoRA fine-tuned DeepSeek-7B model:")
print(f"  Test accuracy: {acc:.4f} ({correct}/{total})")

test_pred_df.to_csv(os.path.join(DATA_PROCESSED, "predictions_finetune.csv"), index=False)

# Merge results
results_path = os.path.join(DATA_PROCESSED, "phase3_results.json")
if os.path.exists(results_path):
    with open(results_path) as f:
        results = json.load(f)
else:
    results = {}

results["LoRA fine-tuning (DeepSeek-7B)"] = acc

with open(results_path, "w") as f:
    json.dump(results, f, indent=2)

total_elapsed = time.time() - overall_start
print(f"\nTotal runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")
print(f"\nDone. All Phase 3 results:")
for k, v in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {k:45s} {v*100:.2f}%")
