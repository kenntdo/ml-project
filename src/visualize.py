import json
import os
import numpy as np
import matplotlib.pyplot as plt


def load_metrics(json_path):
    with open(json_path, "r") as f:
        return json.load(f)


def plot_metrics_bar(results, model_name="CNN", save_path="results/cnn_metrics_bar.png"):
    conditions = list(results.keys())
    f1_scores = [results[c]["f1"] for c in conditions]
    auc_scores = [results[c]["roc_auc"] for c in conditions]

    x = np.arange(len(conditions))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width / 2, f1_scores, width, label="F1 Score")
    bars2 = ax.bar(x + width / 2, auc_scores, width, label="ROC-AUC")

    ax.set_ylabel("Score")
    ax.set_title(f"{model_name} Performance Across Clean & Perturbed Conditions")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=30, ha="right")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved bar chart to {save_path}")


def plot_confusion_matrices(results, conditions_to_plot, model_name="CNN",
                            save_path="results/cnn_confusion_matrices.png"):
    n = len(conditions_to_plot)
    cols = 2
    rows = (n + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(8, 4 * rows))
    axes = np.array(axes).flatten()

    class_names = ["REAL (0)", "FAKE (1)"]

    for idx, cond in enumerate(conditions_to_plot):
        ax = axes[idx]
        cm = np.array(results[cond]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")

        ax.set_title(f"{cond}\nF1: {results[cond]['f1']:.3f} | AUC: {results[cond]['roc_auc']:.3f}")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=11)

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"{model_name} Confusion Matrices", fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrices to {save_path}")


if __name__ == "__main__":
    metrics_path = os.path.join("results", "cnn_metrics.json")
    results = load_metrics(metrics_path)

    plot_metrics_bar(
        results,
        model_name="CNN",
        save_path=os.path.join("results", "cnn_metrics_bar.png"),
    )

    key_conditions = [
        "Clean",
        "JPEG (Q=30)",
        "Blur (r=1.0)",
        "Noise (std=0.10)",
    ]
    plot_confusion_matrices(
        results,
        conditions_to_plot=key_conditions,
        model_name="CNN",
        save_path=os.path.join("results", "cnn_confusion_matrices.png"),
    )