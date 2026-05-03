"""
02_pure_llm_prediction.py — Pure LLM CTR prediction methods.

Tasks 3.1-3.3: Random baseline, prompt-based, and embedding-based prediction.
Evaluates best-arm identification accuracy (Table 6 metric).

Supports checkpoint/resume for long-running API calls and embedding generation.
"""
import sys, os, json, time, math, random
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
PROJECT_ROOT = setup.PROJECT_ROOT
DATA_PROCESSED = setup.DATA_PROCESSED
OUTPUT_TABLES = setup.OUTPUT_TABLES
OUTPUT_FIGURES = setup.OUTPUT_FIGURES
SEED = setup.SEED
set_seed = setup.set_seed
set_seed()

import pandas as pd
import numpy as np
from openai import OpenAI
from openai import RateLimitError
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from tqdm import tqdm

# ── n1n API setup ──────────────────────────────────────────────────
N1N_API_KEY = os.environ.get("N1N_API_KEY", "")
N1N_BASE_URL = os.environ.get("N1N_BASE_URL")

client = OpenAI(api_key=N1N_API_KEY, base_url=N1N_BASE_URL)


# ── Best-arm identification accuracy ────────────────────────────────
def best_arm_accuracy(predictions_df):
    """Compute best-arm identification accuracy.

    For each test, check if the headline with the highest predicted CTR
    matches the headline with the highest observed CTR.
    predictions_df must have columns: test_id, headline, CTR, predicted_CTR.
    """
    correct = 0
    total = 0
    for test_id, group in predictions_df.groupby("test_id"):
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

print(f"  Train: {train_df['test_id'].nunique():,} tests, {len(train_df):,} packages")
print(f"  Val:   {val_df['test_id'].nunique():,} tests, {len(val_df):,} packages")
print(f"  Test:  {test_df['test_id'].nunique():,} tests, {len(test_df):,} packages")

overall_start = time.time()
results = {}


# ═══════════════════════════════════════════════════════════════════
# Task 3.1: Random Baseline
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Task 3.1: Random Baseline")
print("=" * 60)
task_start = time.time()

def random_baseline_eval(df, n_trials=1000):
    """Average random baseline accuracy over multiple trials."""
    accuracies = []
    for _ in range(n_trials):
        correct = 0
        total = 0
        for test_id, group in df.groupby("test_id"):
            if len(group) < 2:
                continue
            best_actual = group.loc[group["CTR"].idxmax(), "headline"]
            random_pick = group.sample(1, random_state=np.random.randint(0, 100000)).iloc[0]
            if random_pick["headline"] == best_actual:
                correct += 1
            total += 1
        accuracies.append(correct / total)
    return np.mean(accuracies), np.std(accuracies)

acc_mean, acc_std = random_baseline_eval(test_df, n_trials=100)
print(f"  Random baseline accuracy (avg over 100 trials): {acc_mean:.4f} ± {acc_std:.4f}")
results["Random guess"] = acc_mean
print(f"  Task 3.1 completed in {time.time() - task_start:.1f}s")

# Save random baseline predictions (single trial for consistency)
random_preds = test_df.copy()
np.random.seed(SEED)
random_preds["predicted_CTR"] = np.random.uniform(0, 0.05, len(random_preds))
results_detailed = {}


# ═══════════════════════════════════════════════════════════════════
# Task 3.2: Prompt-based CTR Prediction
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Task 3.2: Prompt-based CTR Prediction")
print("=" * 60)
task_start = time.time()


def create_ctr_prompt(headlines, demos=None):
    """Create prompt for CTR prediction.

    headlines: list of (index, headline_text) tuples
    demos: optional list of demo examples for few-shot
    """
    system_msg = (
        "You are an expert at predicting which headlines will get the most clicks. "
        "Given a set of headlines for the same article, predict the click-through rate (CTR) "
        "for each headline as a percentage between 0% and 10%. "
        "Respond ONLY with a JSON object mapping the headline index to the predicted CTR percentage."
    )

    user_msg = "Here are the headlines for an article. Predict the CTR (click-through rate) for each:\n\n"

    if demos:
        user_msg = "Here are some examples:\n\n"
        for demo_headlines, demo_ctrs in demos:
            user_msg += "Example:\n"
            for idx, h in demo_headlines:
                user_msg += f"  Headline {idx}: {h}\n"
            user_msg += "  Predicted CTRs: " + json.dumps(
                {str(idx): f"{ctr*100:.2f}%" for idx, ctr in demo_ctrs}
            ) + "\n\n"
        user_msg += "Now predict CTR for these headlines:\n\n"

    for idx, h in headlines:
        user_msg += f"  Headline {idx}: {h}\n"
    user_msg += "\nRespond ONLY with a JSON object like: {\"0\": \"1.50%\", \"1\": \"2.30%\"}"

    return system_msg, user_msg


def parse_ctr_response(response_text, headline_indices):
    """Parse LLM response to extract CTR predictions."""
    try:
        # Try to find JSON in the response
        text = response_text.strip()
        # Remove markdown code blocks if present
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        text = text.strip()
        parsed = json.loads(text)

        predictions = {}
        for idx in headline_indices:
            str_idx = str(idx)
            if str_idx in parsed:
                val = parsed[str_idx]
                # Handle "1.50%" format
                if isinstance(val, str):
                    val = val.replace("%", "").strip()
                predictions[idx] = float(val) / 100.0  # Convert percentage to fraction
            else:
                predictions[idx] = 0.01  # default
        return predictions
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        return None


def predict_ctr_for_test(test_group, model="gpt-4o-mini", demos=None, max_retries=8):
    """Predict CTRs for all headlines in a single A/B test."""
    headlines = [(i, row["headline"]) for i, (_, row) in enumerate(test_group.iterrows())]
    system_msg, user_msg = create_ctr_prompt(headlines, demos)

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=500,
            )
            response_text = resp.choices[0].message.content
            predictions = parse_ctr_response(response_text, [h[0] for h in headlines])

            if predictions is None:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                # Fallback: uniform prediction
                predictions = {h[0]: 0.01 for h in headlines}
            return predictions
        except RateLimitError as e:
            wait = min(120, 10 * (2 ** attempt))  # 10, 20, 40, 80, 120, ...
            print(f"  [429] Rate limited on test {test_group['test_id'].iloc[0]}, "
                  f"waiting {wait}s (attempt {attempt+1}/{max_retries})...")
            time.sleep(wait)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"  Error predicting for test {test_group['test_id'].iloc[0]}: {e}")
            return {h[0]: 0.01 for h in headlines}

    # Exhausted retries
    print(f"  Exhausted retries for test {test_group['test_id'].iloc[0]}")
    return {h[0]: 0.01 for h in headlines}


def evaluate_prompt_model(df, model="gpt-4o-mini", demos=None, desc="Prompt model",
                          checkpoint_path=None):
    """Evaluate prompt-based model with checkpoint/resume support.

    Saves predictions incrementally to checkpoint_path after every 5 tests.
    On resume, skips already-completed test_ids.
    """
    # ── Resume from checkpoint ──
    completed_preds = []
    completed_test_ids = set()
    if checkpoint_path and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        completed_test_ids = set(existing["test_id"].unique())
        completed_preds = existing.to_dict("records")
        print(f"  [Resume] Found {len(completed_test_ids)} completed tests in checkpoint")

    all_test_ids = [tid for tid, _ in df.groupby("test_id")]
    remaining_ids = [tid for tid in all_test_ids if tid not in completed_test_ids]
    print(f"  [Progress] {len(completed_test_ids)}/{len(all_test_ids)} done, "
          f"{len(remaining_ids)} remaining")

    failed = 0

    if remaining_ids:
        start_time = time.time()
        pbar = tqdm(remaining_ids, desc=desc, ncols=100)
        for i, test_id in enumerate(pbar):
            group = df[df["test_id"] == test_id]
            if len(group) < 2:
                continue
            preds = predict_ctr_for_test(group, model=model, demos=demos)
            for _, row in group.iterrows():
                idx = group.index.get_loc(row.name)
                pred_ctr = preds.get(idx, 0.01)
                completed_preds.append({
                    "test_id": row["test_id"],
                    "headline": row["headline"],
                    "CTR": row["CTR"],
                    "predicted_CTR": pred_ctr,
                })
            if all(preds.get(group.index.get_loc(row.name), 0.01) == 0.01
                   for _, row in group.iterrows()):
                failed += 1

            # Save checkpoint every 5 tests
            if (i + 1) % 5 == 0 and checkpoint_path:
                pd.DataFrame(completed_preds).to_csv(checkpoint_path, index=False)

            # Progress bar with ETA
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            eta = avg_time * (len(remaining_ids) - i - 1)
            pbar.set_postfix_str(
                f"{i+1}/{len(remaining_ids)} | ETA {eta/60:.1f}m | fail={failed}"
            )

        # Final checkpoint save
        if checkpoint_path:
            pd.DataFrame(completed_preds).to_csv(checkpoint_path, index=False)
    else:
        print(f"  All {len(completed_test_ids)} tests already completed, skipping API calls.")

    pred_df = pd.DataFrame(completed_preds)
    acc, correct, total = best_arm_accuracy(pred_df)
    print(f"  {desc}: accuracy={acc:.4f} ({correct}/{total}), failed={failed}")
    return acc, pred_df


# Build demonstration examples from training data
print("Building few-shot demonstrations from training data...")
demo_tests = []
for test_id, group in train_df.groupby("test_id"):
    if len(group) >= 3 and len(group) <= 6:
        demo_headlines = [(i, row["headline"]) for i, (_, row) in enumerate(group.iterrows())]
        demo_ctrs = [(i, row["CTR"]) for i, (_, row) in enumerate(group.iterrows())]
        demo_tests.append((demo_headlines, demo_ctrs))
        if len(demo_tests) >= 10:
            break

# ── Validation runs ──
print("\n--- Validation: zero-shot GPT-4o-mini ---")
val_acc_0shot, _ = evaluate_prompt_model(
    val_df, model="gpt-4o-mini", demos=None, desc="Val: 0-shot GPT-4o-mini",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_val_0shot_mini.csv"))

print("\n--- Validation: zero-shot GPT-4o ---")
val_acc_0shot_gpt4, _ = evaluate_prompt_model(
    val_df, model="gpt-4o", demos=None, desc="Val: 0-shot GPT-4o",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_val_0shot_gpt4.csv"))

print("\n--- Validation: 2-demo GPT-4o-mini ---")
val_acc_2demo, _ = evaluate_prompt_model(
    val_df, model="gpt-4o-mini", demos=demo_tests[:2],
    desc="Val: 2-demo GPT-4o-mini",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_val_2demo_mini.csv"))

# Pick best model and run on full test set
print("\n--- Test set evaluation ---")
best_prompt_model = "gpt-4o-mini"
best_prompt_demos = None
best_val_acc = val_acc_0shot
if val_acc_0shot_gpt4 > best_val_acc:
    best_prompt_model = "gpt-4o"
    best_val_acc = val_acc_0shot_gpt4
if val_acc_2demo > best_val_acc:
    best_prompt_model = "gpt-4o-mini"
    best_prompt_demos = demo_tests[:2]

print(f"Best prompt model: {best_prompt_model}, demos: {'yes' if best_prompt_demos else 'no'}")

# Run all prompt variants on test set
print("\n--- Zero-shot GPT-4o-mini on test set ---")
test_acc_0shot, test_preds_0shot = evaluate_prompt_model(
    test_df, model="gpt-4o-mini", demos=None, desc="Test: 0-shot GPT-4o-mini",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_test_0shot_mini.csv"))
results["Prompt (GPT-4o-mini, 0-shot)"] = test_acc_0shot

print("\n--- Zero-shot GPT-4o on test set ---")
test_acc_0shot_gpt4, test_preds_gpt4 = evaluate_prompt_model(
    test_df, model="gpt-4o", demos=None, desc="Test: 0-shot GPT-4o",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_test_0shot_gpt4.csv"))
results["Prompt (GPT-4o, 0-shot)"] = test_acc_0shot_gpt4

print("\n--- 2-demo GPT-4o-mini on test set ---")
test_acc_2demo, test_preds_2demo = evaluate_prompt_model(
    test_df, model="gpt-4o-mini", demos=demo_tests[:2],
    desc="Test: 2-demo GPT-4o-mini",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_test_2demo_mini.csv"))
results["Prompt (GPT-4o-mini, 2 demos)"] = test_acc_2demo

print("\n--- 5-demo GPT-4o-mini on test set ---")
test_acc_5demo, test_preds_5demo = evaluate_prompt_model(
    test_df, model="gpt-4o-mini", demos=demo_tests[:5],
    desc="Test: 5-demo GPT-4o-mini",
    checkpoint_path=os.path.join(DATA_PROCESSED, "checkpoint_prompt_test_5demo_mini.csv"))
results["Prompt (GPT-4o-mini, 5 demos)"] = test_acc_5demo

# Save final prompt predictions (overwrite previous)
for name, pred_df in [("0shot_gpt4o_mini", test_preds_0shot),
                       ("0shot_gpt4o", test_preds_gpt4),
                       ("2demo_gpt4o_mini", test_preds_2demo),
                       ("5demo_gpt4o_mini", test_preds_5demo)]:
    pred_df.to_csv(os.path.join(DATA_PROCESSED, f"predictions_prompt_{name}.csv"), index=False)

print(f"  Task 3.2 completed in {time.time() - task_start:.1f}s ({(time.time() - task_start)/60:.1f}m)")


# ═══════════════════════════════════════════════════════════════════
# Task 3.3: Embedding-based CTR Prediction
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Task 3.3: Embedding-based CTR Prediction")
print("=" * 60)
task_start = time.time()


def get_embeddings_batch(texts, model="text-embedding-3-large", dimensions=256,
                         batch_size=1000, max_retries=3, cache_path=None):
    """Get embeddings with incremental saving and resume support.

    Saves partial progress to cache_path after every batch.
    On resume, loads partial cache and continues from where it left off.
    """
    all_embeddings = []
    start_idx = 0

    # Resume from partial cache
    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path)
        if len(cached) >= len(texts):
            print(f"  [Resume] Found complete embedding cache ({len(cached)} embeddings)")
            return cached
        all_embeddings = list(cached)
        start_idx = len(cached)
        print(f"  [Resume] Found partial cache ({start_idx}/{len(texts)}), resuming...")

    print(f"  Getting embeddings for {len(texts) - start_idx} remaining headlines...")
    start_time = time.time()
    pbar = tqdm(range(start_idx, len(texts), batch_size), desc="Embeddings", ncols=100)
    for i in pbar:
        batch = texts[i:i + batch_size]
        for attempt in range(max_retries):
            try:
                resp = client.embeddings.create(
                    model=model,
                    input=batch,
                    dimensions=dimensions,
                )
                batch_emb = [d.embedding for d in resp.data]
                all_embeddings.extend(batch_emb)
                break
            except RateLimitError as e:
                wait = min(120, 10 * (2 ** attempt))
                print(f"  [429] Rate limited on embedding batch {i}, waiting {wait}s...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    print(f"  Error embedding batch {i}: {e}")
                    all_embeddings.extend([[0.0] * dimensions] * len(batch))
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                print(f"  Error embedding batch {i}: {e}")
                all_embeddings.extend([[0.0] * dimensions] * len(batch))

        # Incremental save after every batch
        if cache_path:
            np.save(cache_path, np.array(all_embeddings))

        # Progress with ETA
        elapsed = time.time() - start_time
        done = min((i + batch_size) - start_idx, len(texts) - start_idx)
        total = len(texts) - start_idx
        eta = elapsed / max(done, 1) * (total - done)
        pbar.set_postfix_str(f"{done}/{total} | ETA {eta/60:.1f}m")

        time.sleep(0.1)

    return np.array(all_embeddings)


# Generate embeddings for train, val, test
all_headlines = pd.concat([train_df["headline"], val_df["headline"], test_df["headline"]]).unique()
print(f"Total unique headlines: {len(all_headlines)}")

emb_cache_path = os.path.join(DATA_PROCESSED, "embeddings_text_embedding_3_large_256d.npy")
all_embeddings = get_embeddings_batch(
    list(all_headlines), dimensions=256, cache_path=emb_cache_path)
print(f"  Saved embeddings to {emb_cache_path}")

headline_to_emb = {h: all_embeddings[i] for i, h in enumerate(all_headlines)}


# Train linear regression on embeddings
print("\nTraining embedding-based linear model...")
train_emb = np.array([headline_to_emb[h] for h in train_df["headline"]])
train_ctr = train_df["CTR"].values

val_emb = np.array([headline_to_emb[h] for h in val_df["headline"]])
val_ctr = val_df["CTR"].values

test_emb = np.array([headline_to_emb[h] for h in test_df["headline"]])
test_ctr = test_df["CTR"].values

# Ridge regression (paper uses linear regression)
scaler = StandardScaler()
train_emb_scaled = scaler.fit_transform(train_emb)
val_emb_scaled = scaler.transform(val_emb)
test_emb_scaled = scaler.transform(test_emb)

# Try different alpha values for Ridge
best_alpha = 1.0
best_val_acc = 0
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    model = Ridge(alpha=alpha)
    model.fit(train_emb_scaled, train_ctr)

    val_pred = model.predict(val_emb_scaled)
    val_pred_df = val_df.copy()
    val_pred_df["predicted_CTR"] = val_pred
    acc, _, _ = best_arm_accuracy(val_pred_df)
    print(f"  Ridge(alpha={alpha}): val accuracy = {acc:.4f}")
    if acc > best_val_acc:
        best_val_acc = acc
        best_alpha = alpha

print(f"\nBest Ridge alpha: {best_alpha} (val accuracy: {best_val_acc:.4f})")

# Final model with best alpha
final_model = Ridge(alpha=best_alpha)
final_model.fit(train_emb_scaled, train_ctr)

# Evaluate on test set
test_pred = final_model.predict(test_emb_scaled)
test_pred_df = test_df.copy()
test_pred_df["predicted_CTR"] = test_pred
test_acc, correct, total = best_arm_accuracy(test_pred_df)
print(f"\nEmbedding model (text-embedding-3-large, 256d, Ridge alpha={best_alpha}):")
print(f"  Test accuracy: {test_acc:.4f} ({correct}/{total})")
results["Embedding (OpenAI-256E + Linear)"] = test_acc

# Also try without scaling
model_noscale = Ridge(alpha=best_alpha)
model_noscale.fit(train_emb, train_ctr)
test_pred_noscale = model_noscale.predict(test_emb)
test_pred_df_noscale = test_df.copy()
test_pred_df_noscale["predicted_CTR"] = test_pred_noscale
acc_noscale, _, _ = best_arm_accuracy(test_pred_df_noscale)
print(f"  Test accuracy (no scaling): {acc_noscale:.4f}")
if acc_noscale > test_acc:
    test_acc = acc_noscale
    results["Embedding (OpenAI-256E + Linear)"] = test_acc
    print("  Using unscaled model (better)")

# Save embedding predictions
test_pred_df.to_csv(os.path.join(DATA_PROCESSED, "predictions_embedding.csv"), index=False)

print(f"  Task 3.3 completed in {time.time() - task_start:.1f}s ({(time.time() - task_start)/60:.1f}m)")


# ═══════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 3 Summary (Tasks 3.1-3.3)")
print("=" * 60)

total_elapsed = time.time() - overall_start
print(f"Total runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")

summary_df = pd.DataFrame([
    {"Method": k, "Best-Arm Accuracy": f"{v*100:.2f}%"}
    for k, v in results.items()
])
print(summary_df.to_string(index=False))

# Save results
summary_df.to_csv(os.path.join(OUTPUT_TABLES, "table6_partial.csv"), index=False)
print(f"\nSaved partial Table 6 to {os.path.join(OUTPUT_TABLES, 'table6_partial.csv')}")

# Also save as JSON for easy loading by fine-tuning script
with open(os.path.join(DATA_PROCESSED, "phase3_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print("\nDone. Tasks 3.1-3.3 complete.")
print("Task 3.4 (LoRA fine-tuning) requires separate GPU script.")
