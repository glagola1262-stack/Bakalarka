import os

# Disable parallel loading on Windows to avoid native thread crashes.
os.environ["HF_ENABLE_PARALLEL_LOADING"] = "false"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# 1. Nastavenia experimentu
SEED = 42
MAX_PER_CLASS = 500
EPOCHS = 1
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
MAX_LENGTH = 256
LEARNING_RATE = 2e-4

DATASET_ID = "TrustAIRLab/HateBenchSet"
MODEL_ID = r"D:\HuggingFace\Qwen2.5-1.5B-Instruct"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Experiment 02 contains the exact 140 test rows used by DeBERTa/ModernBERT.
SHARED_TEST_CSV = os.path.normpath(
    os.path.join(
        BASE_DIR,
        "..",
        "experiment_02_deberta_finetuning",
        "results",
        "predictions.csv"
    )
)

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
print("EXPERIMENT 04 - Qwen2.5-1.5B-Instruct LoRA Fine-tuning")
print("=" * 65)
print("Device:", device)
print("PyTorch:", torch.__version__)

# 2. Load and clean the original dataset
print("\n[1] Loading HateBenchSet...")
dataset = load_dataset(DATASET_ID, "default")
split_name = "train" if "train" in dataset else list(dataset.keys())[0]
df = dataset[split_name].to_pandas()

required_columns = ["text", "hate_label", "pid"]
for column in required_columns:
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
    pd.Series(
        [f"missing_{i}" for i in range(len(df))],
        index=df.index
    )
).astype(str)

# 3. Reproduce the exact balanced sample and group split from Experiment 02
print("\n[2] Reproducing Experiment 02 sample and split...")
class_counts = df["hate_label"].value_counts()
samples_per_class = min(
    MAX_PER_CLASS,
    class_counts.get(0, 0),
    class_counts.get(1, 0)
)

non_hate = df[df["hate_label"] == 0].sample(
    n=samples_per_class,
    random_state=SEED
)
hate = df[df["hate_label"] == 1].sample(
    n=samples_per_class,
    random_state=SEED
)

sample = pd.concat([non_hate, hate]).sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

groups = sample["pid"].values

splitter_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=SEED
)
train_val_idx, test_idx = next(
    splitter_test.split(sample, sample["hate_label"], groups)
)

train_val = sample.iloc[train_val_idx].copy()
test_df = sample.iloc[test_idx].copy()

splitter_val = GroupShuffleSplit(
    n_splits=1,
    test_size=0.1765,
    random_state=SEED
)
train_idx, val_idx = next(
    splitter_val.split(
        train_val,
        train_val["hate_label"],
        train_val["pid"]
    )
)

train_df = train_val.iloc[train_idx].copy().reset_index(drop=True)
val_df = train_val.iloc[val_idx].copy().reset_index(drop=True)
test_df = test_df.copy().reset_index(drop=True)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# 4. Verify that this is exactly the same 140-row test set
if not os.path.exists(SHARED_TEST_CSV):
    raise FileNotFoundError(
        "Could not find Experiment 02 results/predictions.csv:\n"
        + SHARED_TEST_CSV
    )

saved_test = pd.read_csv(SHARED_TEST_CSV)
if len(test_df) != 140 or len(saved_test) != 140:
    raise ValueError(
        f"Expected 140 test rows. Recreated={len(test_df)}, saved={len(saved_test)}"
    )

for column in ["text", "hate_label", "pid"]:
    if column not in saved_test.columns:
        raise ValueError(f"Column {column} is missing from saved test CSV.")
    if test_df[column].astype(str).tolist() != saved_test[column].astype(str).tolist():
        raise ValueError(
            "Recreated test set does not match Experiment 02 predictions.csv "
            f"(column: {column}). Training stopped to prevent an invalid comparison."
        )

print("Shared test verification: PASSED")

# 5. Check PID leakage
train_pids = set(train_df["pid"])
val_pids = set(val_df["pid"])
test_pids = set(test_df["pid"])

assert train_pids.isdisjoint(val_pids)
assert train_pids.isdisjoint(test_pids)
assert val_pids.isdisjoint(test_pids)
print("PID leakage check: PASSED")

# 6. Load Qwen tokenizer and model
print("\n[3] Loading Qwen tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


model_dtype = torch.float16 if device.type == "cuda" else torch.float32

model_dtype = torch.float16 if device.type == "cuda" else torch.float32

print("Loading model from:", MODEL_ID, flush=True)
print("Model dtype:", model_dtype, flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=model_dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True
)

print("Qwen model loaded successfully!", flush=True)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

print("Qwen weights loaded successfully.", flush=True)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

# 7. Attach LoRA adapters
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none"
)
model = get_peft_model(model, lora_config)
model.to(device)
model.print_trainable_parameters()

# 8. Prepare instruction-format examples
SYSTEM_PROMPT = (
    "You are a text classification system. "
    "Classify the given text as exactly one of these labels: "
    "Hate or Non-Hate. Return only the label, without explanation."
)


def prepare_example(text, label):
    answer = "Hate" if int(label) == 1 else "Non-Hate"

    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Text:\n{text}\n\nClassify this text."
        }
    ]

    # Create the chat prompt, including the assistant generation prefix.
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize the prompt and answer separately.
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    answer_ids = tokenizer(
        answer,
        add_special_tokens=False
    )["input_ids"]

    # Add EOS to mark the end of the answer.
    if tokenizer.eos_token_id is not None:
        answer_ids.append(tokenizer.eos_token_id)

    if not answer_ids:
        raise ValueError("Answer tokens are empty.")

    if len(answer_ids) >= MAX_LENGTH:
        raise ValueError("MAX_LENGTH is too small for the answer.")

    # Reserve enough space for the complete answer.
    available_prompt_length = MAX_LENGTH - len(answer_ids)

    # Truncate only the prompt, never the answer.
    prompt_ids = prompt_ids[-available_prompt_length:]

    input_ids = prompt_ids + answer_ids

    # Calculate loss only on answer tokens.
    labels = (
        [-100] * len(prompt_ids)
        + answer_ids.copy()
    )

    return {
        "input_ids": input_ids,
        "labels": labels
    }



class QwenDataset(Dataset):
    def __init__(self, dataframe):
        self.items = [
            prepare_example(row.text, row.hate_label)
            for row in dataframe.itertuples()
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

def collate_batch(batch):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_masks = []
    labels = []

    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(
            item["input_ids"] + [tokenizer.pad_token_id] * pad_len
        )
        attention_masks.append(
            [1] * len(item["input_ids"]) + [0] * pad_len
        )
        labels.append(item["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }

train_dataset = QwenDataset(train_df)
val_dataset = QwenDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

# 9. Fine-tune LoRA adapters
print("\n[4] Starting LoRA fine-tuning...")
optimizer = torch.optim.AdamW(
    [parameter for parameter in model.parameters() if parameter.requires_grad],
    lr=LEARNING_RATE
)

history = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(train_loader):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        (loss / GRADIENT_ACCUMULATION_STEPS).backward()

        if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                1.0
            )
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()

        if (step + 1) % 25 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"- Step {step + 1}/{len(train_loader)} "
                f"- Loss: {loss.item():.4f}"
            )

    # Apply the final incomplete accumulation group.
    if len(train_loader) % GRADIENT_ACCUMULATION_STEPS != 0:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            1.0
        )
        optimizer.step()
        optimizer.zero_grad()

    train_loss = total_loss / max(len(train_loader), 1)

    model.eval()
    val_loss_total = 0.0
    with torch.inference_mode():
        for batch in val_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            val_loss_total += outputs.loss.item()

    val_loss = val_loss_total / max(len(val_loader), 1)
    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss
    })

    print("Training loss:", round(train_loss, 4))
    print("Validation loss:", round(val_loss, 4))

# 10. Save LoRA adapter and tokenizer
print("\n[5] Saving LoRA adapter...")
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

with open(
    os.path.join(RESULTS_DIR, "training_history.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(history, file, indent=4, ensure_ascii=False)

# 11. Evaluate on the exact shared test set
print("\n[6] Evaluating on shared test set...")
model.config.use_cache = True
model.eval()


def predict_label(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Text:\n{text}\n\nClassify this text."}
    ]

    # Create prompt as plain text.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Convert prompt into a PyTorch tensor.
    input_ids = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    )["input_ids"].to(device)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(
        output[0][input_ids.shape[-1]:],
        skip_special_tokens=True
    ).strip().lower()

    if generated.startswith("hate"):
        return 1, generated

    if generated.startswith("non-hate") or generated.startswith("nonhate"):
        return 0, generated

    return -1, generated


predictions = []
raw_outputs = []

for index, text in enumerate(test_df["text"].tolist(), 1):
    prediction, raw_output = predict_label(text)
    predictions.append(prediction)
    raw_outputs.append(raw_output)
    print(f"Processed {index}/{len(test_df)}")

y_true = test_df["hate_label"].tolist()
# Unknown outputs (-1) remain incorrect for accuracy and are not mapped to either class.
y_pred = [prediction if prediction in [0, 1] else 0 for prediction in predictions]

accuracy = accuracy_score(y_true, predictions)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    average="binary",
    pos_label=1,
    zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Non-Hate", "Hate"],
    output_dict=True,
    zero_division=0
)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

metrics = {
    "experiment": "Experiment 04 - Qwen2.5-1.5B-Instruct LoRA",
    "dataset": DATASET_ID,
    "model": MODEL_ID,
    "fine_tuning": "LoRA",
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "test_size": len(test_df),
    "random_seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "accuracy": float(accuracy),
    "precision_hate": float(precision),
    "recall_hate": float(recall),
    "f1_hate": float(f1),
    "unknown_outputs": int(sum(value == -1 for value in predictions)),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "training_history": history,
    "evaluation_note": (
        "Qwen LoRA adapter evaluated on the exact 140 examples "
        "used in Experiment 02 and Experiment 03."
    )
}

results_df = test_df.copy()
results_df["predicted_label"] = y_pred
results_df["predicted_class"] = [
    "Hate" if prediction == 1 else "Non-Hate"
    for prediction in y_pred
]
results_df["raw_model_output"] = raw_outputs
results_df["correct"] = [
    prediction == actual
    for prediction, actual in zip(predictions, y_true)
]

results_df.to_csv(
    os.path.join(RESULTS_DIR, "predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)

with open(
    os.path.join(RESULTS_DIR, "metrics.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4, ensure_ascii=False)

results_df[results_df["correct"] == False].to_csv(
    os.path.join(RESULTS_DIR, "misclassified.csv"),
    index=False,
    encoding="utf-8-sig"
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
print("\nExperiment 04 completed.")
print("Adapter saved in:", MODEL_DIR)
print("Results saved in:", RESULTS_DIR)
