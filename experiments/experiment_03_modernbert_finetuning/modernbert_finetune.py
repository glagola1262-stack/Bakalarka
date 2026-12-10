import os
import json
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from datasets import load_dataset

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


SEED = 42

MAX_PER_CLASS = 500
EPOCHS = 1
BATCH_SIZE = 4
MAX_LENGTH = 128

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01

DATASET_ID = "TrustAIRLab/HateBenchSet"
MODEL_ID = "answerdotai/ModernBERT-base"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "model")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# CPU configuration
# Keep the same pilot settings as Experiment 02 for an initial comparable run.
device = torch.device("cpu")

torch.set_num_threads(4)


# 3. Reproducibility

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


print("=" * 60)
print("EXPERIMENT 03 - ModernBERT-base Fine-tuning")
print("=" * 60)

print("Device:", device)
print("PyTorch:", torch.__version__)


# 4. Loading dataset

print("\n[1] Loading HateBenchSet...")

dataset = load_dataset(DATASET_ID, "default")

split_name = "train" if "train" in dataset else list(dataset.keys())[0]

df = dataset[split_name].to_pandas()

print("Dataset split:", split_name)
print("Total records:", len(df))
print("Columns:", list(df.columns))

print("\n[2] Cleaning dataset...")

required_columns = ["text", "hate_label", "pid"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

df = df.dropna(subset=["text", "hate_label"]).copy()

df["hate_label"] = pd.to_numeric(
    df["hate_label"], errors="coerce"
)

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

print("Records after cleaning:", len(df))

print("\nClass distribution:")
print(df["hate_label"].value_counts().sort_index())


print("\n[3] Selecting balanced sample...")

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

sample = pd.concat(
    [non_hate, hate]
).sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

print("Selected samples:", len(sample))
print(sample["hate_label"].value_counts().sort_index())

print("\n[4] Splitting dataset...")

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

train_df = train_val.iloc[train_idx].copy()
val_df = train_val.iloc[val_idx].copy()

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nTrain class distribution:")
print(train_df["hate_label"].value_counts().sort_index())

print("\nValidation class distribution:")
print(val_df["hate_label"].value_counts().sort_index())

print("\nTest class distribution:")
print(test_df["hate_label"].value_counts().sort_index())

# Check that no PID appears in multiple splits
train_pids = set(train_df["pid"])
val_pids = set(val_df["pid"])
test_pids = set(test_df["pid"])

assert train_pids.isdisjoint(val_pids)
assert train_pids.isdisjoint(test_pids)
assert val_pids.isdisjoint(test_pids)

print("\nPID leakage check: passed")

print("\n[5] Loading ModernBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Tokenizer loaded successfully")

class HateSpeechDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.texts = dataframe["text"].tolist()

        self.labels = dataframe["hate_label"].tolist()

        self.tokenizer = tokenizer

        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = self.texts[index]

        label = self.labels[index]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


train_dataset = HateSpeechDataset(
    train_df, tokenizer, MAX_LENGTH
)

val_dataset = HateSpeechDataset(
    val_df, tokenizer, MAX_LENGTH
)

test_dataset = HateSpeechDataset(
    test_df, tokenizer, MAX_LENGTH
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("\n[6] Loading ModernBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=2,
    id2label={
        0: "Non-Hate",
        1: "Hate"
    },
    label2id={
        "Non-Hate": 0,
        "Hate": 1
    }
)

model.to(device)


model.to(device=device, dtype=torch.float32)

for name, parameter in model.named_parameters():
    if not torch.isfinite(parameter).all():
        raise ValueError(
            f"Non-finite model parameter: {name}"
        )

print("Model loaded successfully")
print("Model dtype:", next(model.parameters()).dtype)



optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_steps = len(train_loader) * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)


def evaluate(model, dataloader):

    model.eval()

    all_predictions = []
    all_labels = []

    total_loss = 0

    with torch.inference_mode():

        for batch in dataloader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            total_loss += outputs.loss.item()

            predictions = outputs.logits.argmax(dim=-1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                batch["labels"].cpu().tolist()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="binary",
            pos_label=1,
            zero_division=0
        )
    )

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "predictions": all_predictions,
        "labels": all_labels
    }


print("\n[7] Starting fine-tuning...")

history = []

best_f1 = -1

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    
    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        # Kontrola numerickej stability
        if not torch.isfinite(loss):
            print("\nERROR: Non-finite loss detected!")
            print("Step:", step + 1)
            print("Labels:", batch["labels"].tolist())
            print(
                "Attention mask:",
                batch["attention_mask"].sum(dim=1).tolist()
            )
            print("Logits:", outputs.logits)

            raise ValueError("Non-finite loss detected!")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item()

        if (step + 1) % 10 == 0:
            print(
                f"Step {step + 1}/{len(train_loader)} "
                f"- Loss: {loss.item():.4f}"
            )


    train_loss = total_train_loss / len(train_loader)

    val_results = evaluate(model, val_loader)

    print("\nTraining loss:", round(train_loss, 4))
    print("Validation loss:", round(val_results["loss"], 4))
    print("Validation accuracy:", round(val_results["accuracy"], 4))
    print("Validation F1:", round(val_results["f1"], 4))

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_results["loss"],
        "validation_accuracy": val_results["accuracy"],
        "validation_f1": val_results["f1"]
    })

    if val_results["f1"] > best_f1:

        best_f1 = val_results["f1"]

        model.save_pretrained(MODEL_DIR)

        tokenizer.save_pretrained(MODEL_DIR)

        print("Best model saved.")


print("\n[8] Loading best model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)


print("\n[9] Final test evaluation...")

test_results = evaluate(model, test_loader)

y_true = test_results["labels"]
y_pred = test_results["predictions"]

print("\nFINAL RESULTS")
print("-" * 40)

print(f"Accuracy:  {test_results['accuracy']:.4f}")
print(f"Precision: {test_results['precision']:.4f}")
print(f"Recall:    {test_results['recall']:.4f}")
print(f"F1-score:  {test_results['f1']:.4f}")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Non-Hate", "Hate"],
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)


# 16. Saving metrics

metrics = {
    "experiment": "Experiment 03 - ModernBERT Fine-tuning",
    "dataset": DATASET_ID,
    "model": MODEL_ID,
    "sample_size": len(sample),
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "test_size": len(test_df),
    "random_seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "accuracy": test_results["accuracy"],
    "precision_hate": test_results["precision"],
    "recall_hate": test_results["recall"],
    "f1_hate": test_results["f1"],
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "training_history": history,
    "evaluation_note": (
        "Pilot fine-tuning experiment. "
        "Results are based on a limited balanced sample."
    )
}

with open(
    os.path.join(RESULTS_DIR, "metrics.json"),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4,
        ensure_ascii=False
    )


results_df = test_df.copy()

results_df["predicted_label"] = y_pred

results_df["predicted_class"] = [
    "Hate" if prediction == 1 else "Non-Hate"
    for prediction in y_pred
]

results_df["correct"] = (
    results_df["hate_label"]
    == results_df["predicted_label"]
)

results_df.to_csv(
    os.path.join(RESULTS_DIR, "predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)

errors = results_df[
    results_df["correct"] == False
]

errors.to_csv(
    os.path.join(RESULTS_DIR, "misclassified.csv"),
    index=False,
    encoding="utf-8-sig"
)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Hate", "Hate"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("ModernBERT-base - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "confusion_matrix.png"),
    dpi=200
)

plt.close()


history_df = pd.DataFrame(history)

history_df.to_csv(
    os.path.join(RESULTS_DIR, "training_history.csv"),
    index=False
)

plt.figure()

plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history_df["epoch"],
    history_df["validation_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ModernBERT Training History")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "training_history.png"),
    dpi=200
)

plt.close()


print("\n" + "=" * 60)
print("EXPERIMENT 03 COMPLETED")
print("=" * 60)

print("Test samples:", len(test_df))

print(
    "Correct predictions:",
    int(results_df["correct"].sum())
)

print(
    "Incorrect predictions:",
    len(errors)
)

print("\nResults saved in:", RESULTS_DIR)
print("Figures saved in:", FIGURES_DIR)
print("Model saved in:", MODEL_DIR)

print("\nGenerated files:")
print("- metrics.json")
print("- predictions.csv")
print("- misclassified.csv")
print("- training_history.csv")
print("- confusion_matrix.png")
print("- training_history.png")

