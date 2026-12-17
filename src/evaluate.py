
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

from tensorflow.keras.models import load_model

from .preprocessing import load_and_prepare_data


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)


def print_confusion_matrix(cm):
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("                 No Rain    Rain")
    print(f"Actual No Rain   {tn:8}   {fp:8}")
    print(f"Actual Rain     {fn:8}   {tp:8}")

    print("\nConfusion Matrix Details:")
    print(f"True Negative (TN): {tn}")
    print(f"False Positive (FP): {fp}")
    print(f"False Negative (FN): {fn}")
    print(f"True Positive (TP): {tp}")


def plot_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No Rain", "Rain"])
    ax.set_yticklabels(["No Rain", "Rain"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black"
            )

    fig.colorbar(image)

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / f"{model_name.lower()}_confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)


def evaluate_model(model_name, model, X_test, y_test):
    print(f"\n{model_name} EVALUATION RESULTS")

    probabilities = model.predict(
        X_test,
        verbose=0
    ).ravel()

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nEvaluation Metrics:")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {auc_score:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["No Rain", "Rain"],
            zero_division=0
        )
    )

    print_confusion_matrix(cm)

    plot_confusion_matrix(cm, model_name)

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc_score),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist()
    }


def plot_roc_comparison(ann_results, dnn_results):
    fig, ax = plt.subplots(figsize=(8, 6))

    ann_auc = auc(
        ann_results["fpr"],
        ann_results["tpr"]
    )

    dnn_auc = auc(
        dnn_results["fpr"],
        dnn_results["tpr"]
    )

    ax.plot(
        ann_results["fpr"],
        ann_results["tpr"],
        label=f"ANN (AUC = {ann_auc:.4f})"
    )

    ax.plot(
        dnn_results["fpr"],
        dnn_results["tpr"],
        label=f"DNN (AUC = {dnn_auc:.4f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title("ANN vs DNN ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / "roc_curve_comparison.png",
        dpi=150
    )

    plt.close(fig)


def main():
    print("WEATHER ANN AND DNN MODEL EVALUATION")

    print("\nLoading test dataset...")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor,
        df
    ) = load_and_prepare_data()

    print(f"Test records: {len(y_test):,}")

    print("\nLoading trained models...")

    ann_model = load_model(
        MODEL_DIR / "ann.keras"
    )

    dnn_model = load_model(
        MODEL_DIR / "dnn.keras"
    )

    print("ANN model loaded.")
    print("DNN model loaded.")

    ann_results = evaluate_model(
        "ANN",
        ann_model,
        X_test,
        y_test
    )

    dnn_results = evaluate_model(
        "DNN",
        dnn_model,
        X_test,
        y_test
    )

    print("\nMODEL COMPARISON")

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    print(
        f"{'Metric':<15}"
        f"{'ANN':>12}"
        f"{'DNN':>12}"
    )

    for metric in metrics:
        print(
            f"{metric:<15}"
            f"{ann_results[metric]:>12.4f}"
            f"{dnn_results[metric]:>12.4f}"
        )

    comparison = {
        "ANN": {
            key: value
            for key, value in ann_results.items()
            if key not in ["fpr", "tpr"]
        },
        "DNN": {
            key: value
            for key, value in dnn_results.items()
            if key not in ["fpr", "tpr"]
        }
    }

    comparison_path = RESULT_DIR / "comparison.json"

    with open(
        comparison_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            comparison,
            file,
            indent=4
        )

    plot_roc_comparison(
        ann_results,
        dnn_results
    )

    print("\nGenerated Files:")
    print("ANN confusion matrix")
    print("DNN confusion matrix")
    print("ROC curve comparison")
    print("Model comparison JSON")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
