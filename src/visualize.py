import json
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_metrics_bar(results, title, save_path):
    conditions = list(results.keys())
    f1_scores = [results[c]["f1"] for c in conditions]
    auc_scores = [results[c]["roc_auc"] for c in conditions]

    x = np.arange(len(conditions))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width / 2, f1_scores, width, label="F1 Score")
    bars2 = ax.bar(x + width / 2, auc_scores, width, label="ROC-AUC")

    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=30, ha="right")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_confusion_matrices(results, conditions, title, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    axes = axes.flatten()
    class_names = ["REAL (0)", "FAKE (1)"]

    for idx, cond in enumerate(conditions):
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
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    with open(os.path.join("results", "cnn_metrics.json"), "r") as f:
        results = json.load(f)

    plot_metrics_bar(results, "CNN Performance Across Clean & Perturbed Conditions", os.path.join("results", "cnn_metrics_bar.png"))
    plot_confusion_matrices(results, ["Clean", "JPEG (Q=30)", "Blur (r=1.0)", "Noise (std=0.10)"], "CNN Confusion Matrices", os.path.join("results", "cnn_confusion_matrices.png"))
    print("Saved plots to results/")