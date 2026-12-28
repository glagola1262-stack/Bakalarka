import os
os.environ["HF_ENABLE_PARALLEL_LOADING"] = "false"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

SEED = 42
MAX_PER_CLASS = 500
MAX_NEW_TOKENS = 4
DATASET_ID = "TrustAIRLab/HateBenchSet"
BASE_MODEL_DIR = r"D:\HuggingFace\Qwen2.5-1.5B-Instruct"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ADAPTER_DIR = os.path.join(BASE_DIR, "model")
SHARED_TEST_CSV = os.path.normpath(os.path.join(
    BASE_DIR, "..", "experiment_02_deberta_finetuning", "results", "predictions.csv"
))
os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.empty_cache()
else:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

print("=" * 65)
print("EXPERIMENT 04 - Qwen2.5-1.5B-Instruct LoRA evaluation only")
print("=" * 65)
print("Device:", device)
print("PyTorch:", torch.__version__)

# Verify saved adapter files. This script does not train.
for filename in ("adapter_config.json", "adapter_model.safetensors"):
    path = os.path.join(ADAPTER_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Saved LoRA adapter file not found: {path}")

print("\n[1] Loading HateBenchSet...")
dataset = load_dataset(DATASET_ID, "default")
split_name = "train" if "train" in dataset else list(dataset.keys())[0]
df = dataset[split_name].to_pandas()

for column in ("text", "hate_label", "pid"):
    if column not in df.columns:
        raise ValueError(f"Missing dataset column: {column}")

df = df.dropna(subset=["text", "hate_label"]).copy()
df["hate_label"] = pd.to_numeric(df["hate_label"], errors="coerce")
df = df.dropna(subset=["hate_label"]).copy()
df["hate_label"] = df["hate_label"].astype(int)
df = df[df["hate_label"].isin([0, 1])].copy()
df["text"] = df["text"].astype(str)
df = df[df["text"].str.strip() != ""].copy()
df = df.drop_duplicates(subset=["text"]).copy()
df["pid"] = df["pid"].fillna(
    pd.Series([f"missing_{i}" for i in range(len(df))], index=df.index)
).astype(str)

print("\n[2] Reproducing exact shared test split...")
counts = df["hate_label"].value_counts()
n = min(MAX_PER_CLASS, counts.get(0, 0), counts.get(1, 0))
non_hate = df[df["hate_label"] == 0].sample(n=n, random_state=SEED)
hate = df[df["hate_label"] == 1].sample(n=n, random_state=SEED)
sample = pd.concat([non_hate, hate]).sample(frac=1, random_state=SEED).reset_index(drop=True)

splitter_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
train_val_idx, test_idx = next(
    splitter_test.split(sample, sample["hate_label"], sample["pid"].values)
)
train_val = sample.iloc[train_val_idx].copy()
test_df = sample.iloc[test_idx].copy().reset_index(drop=True)

splitter_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)
train_idx, val_idx = next(
    splitter_val.split(train_val, train_val["hate_label"], train_val["pid"])
)
train_df = train_val.iloc[train_idx].copy()
val_df = train_val.iloc[val_idx].copy()
print("Train:", len(train_df), "Validation:", len(val_df), "Test:", len(test_df))

if not os.path.isfile(SHARED_TEST_CSV):
    raise FileNotFoundError(f"Experiment 02 predictions.csv not found: {SHARED_TEST_CSV}")
saved_test = pd.read_csv(SHARED_TEST_CSV)
if len(test_df) != 140 or len(saved_test) != 140:
    raise ValueError(f"Expected 140 test rows; recreated={len(test_df)}, saved={len(saved_test)}")
for column in ("text", "hate_label", "pid"):
    if column not in saved_test.columns:
        raise ValueError(f"Column {column} missing from saved test CSV.")
    if test_df[column].astype(str).tolist() != saved_test[column].astype(str).tolist():
        raise ValueError(f"Recreated test set does not match Experiment 02 in column: {column}")
print("Shared test verification: PASSED")

SYSTEM_PROMPT = (
    "You are a text classification system. "
    "Classify the given text as exactly one of these labels: "
    "Hate or Non-Hate. Return only the label, without explanation."
)

print("\n[3] Loading tokenizer and base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
dtype = torch.float16 if device.type == "cuda" else torch.float32
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
    local_files_only=True,
)

print("\n[4] Loading saved LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, is_trainable=False)
model.to(device)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = True
model.eval()
print("Saved LoRA adapter loaded successfully.")

def predict_label(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Text:\n{text}\n\nClassify this text."},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        output[0, input_ids.shape[-1]:], skip_special_tokens=True
    ).strip().lower()

    # Check Non-Hate first: its name contains the word "hate".
    if generated.startswith("non-hate") or generated.startswith("nonhate"):
        return 0, generated
    if generated.startswith("hate"):
        return 1, generated
    return -1, generated

print("\n[5] Evaluating on shared test set...")
predictions, raw_outputs = [], []
for index, text in enumerate(test_df["text"].tolist(), 1):
    prediction, raw_output = predict_label(text)
    predictions.append(prediction)
    raw_outputs.append(raw_output)
    print(f"Processed {index}/{len(test_df)}: prediction={prediction}, output={raw_output!r}")

y_true = test_df["hate_label"].tolist()

unknown_count = sum(p == -1 for p in predictions)

y_pred = [
    p if p in (0, 1) else 0
    for p in predictions
]

accuracy = accuracy_score(y_true, y_pred)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    average="binary",
    pos_label=1,
    zero_division=0
)
report = classification_report(
    y_true, y_pred, labels=[0, 1],
    target_names=["Non-Hate", "Hate"], output_dict=True, zero_division=0
)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

metrics = {
    "experiment": "Experiment 04 - Qwen2.5-1.5B-Instruct LoRA",
    "dataset": DATASET_ID,
    "base_model": BASE_MODEL_DIR,
    "adapter": ADAPTER_DIR,
    "fine_tuning": "LoRA",
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "test_size": len(test_df),
    "random_seed": SEED,
    "accuracy": float(accuracy),
    "precision_hate": float(precision),
    "recall_hate": float(recall),
    "f1_hate": float(f1),
    "unknown_outputs": int(sum(p == -1 for p in predictions)),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "evaluation_note": "Saved LoRA adapter evaluated on the exact shared 140-row test set. No training was performed by this script.",
}

results_df = test_df.copy()
results_df["predicted_label"] = y_pred
results_df["predicted_class"] = ["Hate" if p == 1 else "Non-Hate" for p in y_pred]
results_df["raw_model_output"] = raw_outputs
results_df["correct"] = [p == actual for p, actual in zip(predictions, y_true)]
results_df.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False, encoding="utf-8-sig")

with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4, ensure_ascii=False)

results_df[results_df["correct"] == False].to_csv(
    os.path.join(RESULTS_DIR, "misclassified.csv"), index=False, encoding="utf-8-sig"
)

print("\nFINAL RESULTS")
print("-" * 40)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print("Confusion matrix:")
print(cm)
print("Unknown outputs:", metrics["unknown_outputs"])
print("\nExperiment 04 evaluation completed. No retraining was performed.")
print("Adapter loaded from:", ADAPTER_DIR)
print("Results saved in:", RESULTS_DIR)
