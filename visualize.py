import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Create output folder
output = Path("results/graphs")
output.mkdir(parents=True, exist_ok=True)

rows = []

# Model display names
model_names = {
    "lr": "Logistic Regression",
    "svm": "SVM",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "muril": "MuRIL",
    "mbert": "mBERT",
    "banglabert": "BanglaBERT",
    "xlmr": "XLM-RoBERTa"
}

# Read all model results
for p in Path("results").rglob("metrics.json"):

    d = json.loads(p.read_text())
    name = d["model"]
    display_name = model_names.get(name, name)

    rows.append({
        "Model": display_name,
        "Accuracy": d["accuracy"],
        "Precision": d["macro_precision"],
        "Recall": d["macro_recall"],
        "Macro F1": d["macro_f1"],
        "Weighted F1": d["weighted_f1"],
        "Training Seconds": d["training_seconds"]
    })

    # Generate Confusion Matrix
    fig, ax = plt.subplots(figsize=(7, 6))

    cm = np.array(d["confusion_matrix"])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Neutral", "Positive"]
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(f"{display_name} - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        output / f"{name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# Check whether results exist
if not rows:
    raise RuntimeError("No metrics.json files found in results folder.")

# Create comparison table
df = pd.DataFrame(rows)

df = df.sort_values(
    "Macro F1",
    ascending=False
).reset_index(drop=True)

# Save comparison CSV
df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# ----------------------------------
# Graph 1: Overall Model Comparison
# ----------------------------------

df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "Macro F1"]
].plot(
    kind="bar",
    figsize=(15, 8),
    width=0.8
)

plt.title("Performance Comparison of All Models")
plt.xlabel("Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.legend(loc="upper right")
plt.tight_layout()

plt.savefig(
    output / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ----------------------------------
# Graph 2: Macro F1-score Comparison
# ----------------------------------

plt.figure(figsize=(14, 7))

bars = plt.bar(
    df["Model"],
    df["Macro F1"]
)

for bar, score in zip(bars, df["Macro F1"]):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.015,
        f"{score:.2%}",
        ha="center",
        fontsize=10
    )

plt.title("Macro F1-score Comparison")
plt.xlabel("Models")
plt.ylabel("Macro F1-score")
plt.ylim(0, 1)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ----------------------------------
# Graph 3: Accuracy Comparison
# ----------------------------------

plt.figure(figsize=(14, 7))

bars = plt.bar(
    df["Model"],
    df["Accuracy"]
)

for bar, score in zip(bars, df["Accuracy"]):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.015,
        f"{score:.2%}",
        ha="center",
        fontsize=10
    )

plt.title("Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ----------------------------------
# Graph 4: Training Time Comparison
# ----------------------------------

plt.figure(figsize=(14, 7))

training_minutes = df["Training Seconds"] / 60

bars = plt.bar(
    df["Model"],
    training_minutes
)

for bar, minutes in zip(bars, training_minutes):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        minutes,
        f"{minutes:.2f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.title("Training Time Comparison")
plt.xlabel("Models")
plt.ylabel("Training Time (Minutes)")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.margins(y=0.12)
plt.tight_layout()

plt.savefig(
    output / "training_time_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ----------------------------------
# Display Final Results
# ----------------------------------

print("\n" + "=" * 80)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 80)

print(df.to_string(index=False))

best = df.iloc[0]

print("\nTotal Models:", len(df))
print("Best Model:", best["Model"])
print(f"Best Model Accuracy: {best['Accuracy']:.2%}")
print(f"Best Macro F1-score: {best['Macro F1']:.2%}")
print("\nComparison CSV saved successfully.")
print("All graphs saved in results/graphs")
print("Visualization completed successfully!")