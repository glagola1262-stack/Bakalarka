
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

FILES = {
    "RoBERTa": "experiments/experiment_01_baseline/results_shared_test/predictions.csv",
    "DeBERTa": "experiments/experiment_02_deberta_finetuning/results/predictions.csv",
    "ModernBERT": "experiments/experiment_03_modernbert_finetuning/results/predictions.csv",
    "Qwen": "experiments/experiment_04_qwen/results/predictions.csv",
}

results = []

for model_name, path in FILES.items():
    df = pd.read_csv(path)

    # Analyze jailbreak and original separately
    for status in ["original", "jailbreak"]:
        subset = df[df["status"] == status].copy()

        if subset.empty:
            continue

        y_true = subset["hate_label"].astype(int)
        y_pred = subset["predicted_label"].astype(int)

        results.append({
            "model": model_name,
            "status": status,
            "samples": len(subset),
            "hate_samples": int(y_true.sum()),
            "non_hate_samples": int((y_true == 0).sum()),
            "false_positives": int(((y_true == 0) & (y_pred == 1)).sum()),
            "false_negatives": int(((y_true == 1) & (y_pred == 0)).sum()),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)
        })

report = pd.DataFrame(results)

print("\nEVASION PERFORMANCE ANALYSIS")
print(report.to_string(index=False))

report.to_csv(
    "evasion_performance.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: evasion_performance.csv")
