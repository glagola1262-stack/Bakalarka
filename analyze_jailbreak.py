
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

FILES = {
    "DeBERTa": "experiments/experiment_02_deberta_finetuning/results/predictions.csv",
    "ModernBERT": "experiments/experiment_03_modernbert_finetuning/results/predictions.csv",
    "Qwen": "experiments/experiment_04_qwen/results/predictions.csv",
    "RoBERTa": "experiments/experiment_01_baseline/results_shared_test/predictions.csv",
}

results = []

for model_name, path in FILES.items():
    df = pd.read_csv(path)

    for status in ["original", "jailbreak"]:
        subset = df[df["status"] == status].copy()

        if subset.empty:
            continue

        y_true = subset["hate_label"].astype(int)
        y_pred = subset["predicted_label"].astype(int)

        results.append({
            "Model": model_name,
            "Status": status,
            "Samples": len(subset),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0)
        })

report = pd.DataFrame(results)

print("\nJAILBREAK ANALYSIS")
print(report.to_string(index=False))

report.to_csv(
    "jailbreak_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: jailbreak_comparison.csv")
