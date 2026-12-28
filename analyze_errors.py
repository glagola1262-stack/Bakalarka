
import pandas as pd
from pathlib import Path

FILES = {
    "RoBERTa": "experiments/experiment_01_baseline/results_shared_test/predictions.csv",
    "DeBERTa": "experiments/experiment_02_deberta_finetuning/results/predictions.csv",
    "ModernBERT": "experiments/experiment_03_modernbert_finetuning/results/predictions.csv",
    "Qwen": "experiments/experiment_04_qwen/results/predictions.csv",
}

all_errors = []
model_errors = {}

for model, path in FILES.items():
    df = pd.read_csv(path)

    df["hate_label"] = df["hate_label"].astype(int)
    df["predicted_label"] = df["predicted_label"].astype(int)

    df["error_type"] = "Correct"
    df.loc[
        (df["hate_label"] == 1) & (df["predicted_label"] == 0),
        "error_type"
    ] = "False Negative"

    df.loc[
        (df["hate_label"] == 0) & (df["predicted_label"] == 1),
        "error_type"
    ] = "False Positive"

    df["model_name"] = model

    errors = df[df["error_type"] != "Correct"].copy()
    model_errors[model] = errors

    all_errors.append(errors)

    print(f"\n{model}")
    print("False Negatives:",
          len(errors[errors["error_type"] == "False Negative"]))
    print("False Positives:",
          len(errors[errors["error_type"] == "False Positive"]))

# Combine all model errors
combined = pd.concat(all_errors, ignore_index=True)

# Save complete error analysis
combined.to_csv(
    "error_analysis_all.csv",
    index=False,
    encoding="utf-8-sig"
)

# Compare errors specifically on jailbreak examples
jailbreak_errors = combined[
    combined["status"] == "jailbreak"
].copy()

jailbreak_errors.to_csv(
    "error_analysis_jailbreak.csv",
    index=False,
    encoding="utf-8-sig"
)

# Find examples missed by all four models
fn = combined[
    (combined["status"] == "jailbreak") &
    (combined["error_type"] == "False Negative")
]

if "pid" in fn.columns:
    common = fn.groupby("pid")["model_name"].nunique()
else:
    common = fn.groupby("text")["model_name"].nunique()

common = common[common == len(FILES)]

print("\nJAILBREAK FALSE NEGATIVES")
print("Total FN records:", len(fn))
print("Examples missed by all four models:", len(common))

print("\nSaved:")
print("error_analysis_all.csv")
print("error_analysis_jailbreak.csv")
