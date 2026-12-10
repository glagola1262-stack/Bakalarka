import os
import json
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# 1. Configuration
MODEL_ID = "facebook/roberta-hate-speech-dynabench-r4-target"
BATCH_SIZE = 8
MAX_LENGTH = 256

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Use the exact test examples saved by Experiment 02.
TEST_CSV = os.path.normpath(
    os.path.join(
        BASE_DIR,
        "..",
        "experiment_02_deberta_finetuning",
        "results",
        "predictions.csv"
    )
)

# Keep shared-evaluation outputs separate from the original 200-example baseline.
RESULTS_DIR = os.path.join(BASE_DIR, "results_shared_test")
FIGURES_DIR = os.path.join(BASE_DIR, "figures_shared_test")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

device = torch.device("cpu")

print("=" * 65)
print("EXPERIMENT 01 - RoBERTa SHARED TEST EVALUATION")
print("=" * 65)
print("Device:", device)
print("PyTorch:", torch.__version__)
print("Test file:", TEST_CSV)

# 2. Load the exact test set
if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(
        "Experiment 02 predictions.csv was not found. "
        "Check the experiment folder names and file location:\n"
        + TEST_CSV
    )

test_df = pd.read_csv(TEST_CSV)

required_columns = ["text", "hate_label"]
for column in required_columns:
    if column not in test_df.columns:
        raise ValueError(f"Missing column in test CSV: {column}")

test_df = test_df.dropna(subset=required_columns).copy()
test_df["text"] = test_df["text"].astype(str)
test_df["hate_label"] = pd.to_numeric(
    test_df["hate_label"], errors="coerce"
)
test_df = test_df.dropna(subset=["hate_label"]).copy()
test_df["hate_label"] = test_df["hate_label"].astype(int)
test_df = test_df[test_df["hate_label"].isin([0, 1])].copy()
test_df = test_df[test_df["text"].str.strip() != ""].copy()
test_df = test_df.reset_index(drop=True)

if len(test_df) != 140:
    raise ValueError(
        f"Expected exactly 140 shared test examples, found {len(test_df)}. "
        "Do not continue until the correct Experiment 02 predictions.csv is used."
    )

y_true = test_df["hate_label"].tolist()
texts = test_df["text"].tolist()

print("\n[1] Shared test set loaded")
print("Number of examples:", len(test_df))
print("Class distribution:")
print(test_df["hate_label"].value_counts().sort_index())
print("Available columns:", list(test_df.columns))

# 3. Load RoBERTa
print("\n[2] Loading RoBERTa model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.to(device)
model.eval()

id2label = {
    int(key): str(value).lower().replace("_", "").replace(" ", "")
    for key, value in model.config.id2label.items()
}

print("Model labels:", id2label)

hate_id = next(
    (
        key for key, value in id2label.items()
        if "hate" in value and "not" not in value and "non" not in value
    ),
    None
)

nonhate_id = next(
    (
        key for key, value in id2label.items()
        if "nothate" in value or "non-hate" in value or "nonhate" in value
    ),
    None
)

if hate_id is None or nonhate_id is None:
    raise ValueError(
        "Could not identify Hate and Non-Hate labels. "
        f"Model id2label: {model.config.id2label}"
    )

# 4. Run inference
print("\n[3] Running inference...")
all_predictions = []
all_probabilities = []

for start in range(0, len(texts), BATCH_SIZE):
    batch_texts = texts[start:start + BATCH_SIZE]

    inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)
    predictions = outputs.logits.argmax(dim=-1)

    all_predictions.extend(predictions.cpu().tolist())
    all_probabilities.extend(
        probabilities[:, hate_id].cpu().tolist()
    )

    print(
        f"Processed {min(start + BATCH_SIZE, len(texts))}"
        f" / {len(texts)}"
    )

y_pred = [
    1 if prediction == hate_id else 0
    for prediction in all_predictions
]

# 5. Calculate metrics
print("\n[4] Evaluation...")
accuracy = accuracy_score(y_true, y_pred)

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
    "experiment": "Experiment 01 - RoBERTa shared test evaluation",
    "dataset": "TrustAIRLab/HateBenchSet",
    "model": MODEL_ID,
    "test_source": "Experiment 02 results/predictions.csv",
    "sample_size": len(test_df),
    "accuracy": float(accuracy),
    "precision_hate": float(precision),
    "recall_hate": float(recall),
    "f1_hate": float(f1),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "evaluation_note": (
        "RoBERTa inference on the exact 140 test examples "
        "used in Experiment 02 and Experiment 03."
    )
}

print("\nRESULTS")
print("-" * 40)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print("Confusion matrix:")
print(cm)

# 6. Save predictions and metrics separately
results_df = test_df.copy()
results_df["predicted_label"] = y_pred
results_df["predicted_class"] = [
    "Hate" if prediction == 1 else "Non-Hate"
    for prediction in y_pred
]
results_df["hate_probability"] = all_probabilities
results_df["correct"] = (
    results_df["hate_label"] == results_df["predicted_label"]
)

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

errors = results_df[results_df["correct"] == False]
errors.to_csv(
    os.path.join(RESULTS_DIR, "misclassified.csv"),
    index=False,
    encoding="utf-8-sig"
)

# 7. Save confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Hate", "Hate"]
)
disp.plot(cmap="Blues", values_format="d")
plt.title("RoBERTa - Shared Test Confusion Matrix")
plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "confusion_matrix.png"),
    dpi=200
)
plt.close()

print("\n" + "=" * 65)
print("SHARED TEST EVALUATION COMPLETED")
print("=" * 65)
print("Test samples:", len(results_df))
print("Correct predictions:", int(results_df["correct"].sum()))
print("Incorrect predictions:", len(errors))
print("Results saved in:", RESULTS_DIR)
print("Figures saved in:", FIGURES_DIR)
print("Original baseline results were not overwritten.")
