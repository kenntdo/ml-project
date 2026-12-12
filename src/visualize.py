import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.append(".")
from models.model_cnn import CNN
from src.dataset import CIFAKEDataset, get_file_lists
from src.perturbations import gaussian_blur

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

def plot_sample_predictions(model, test_paths, test_labels, image_size, device, title, save_path, perturbation_fn=None):
    torch.manual_seed(42)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    class_names = ["REAL", "FAKE"]

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist())
    ])

    test_set = CIFAKEDataset(test_paths, test_labels, transform=transform, perturbation_fn=perturbation_fn)
    loader = DataLoader(test_set, batch_size=64, shuffle=True, num_workers=0)

    correct_samples = []
    wrong_samples = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device)).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            labels_np = labels.numpy().astype(int)

            for img, label, pred, prob in zip(images, labels_np, preds, probs):
                if pred == label and len(correct_samples) < 4:
                    correct_samples.append((img, label, pred, prob))
                elif pred != label and len(wrong_samples) < 4:
                    wrong_samples.append((img, label, pred, prob))
            if len(correct_samples) == 4 and len(wrong_samples) == 4:
                break

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
    rows = [("Correct", correct_samples), ("Incorrect", wrong_samples)]

    for row_idx, (row_label, samples) in enumerate(rows):
        for col_idx, (img, label, pred, prob) in enumerate(samples):
            ax = axes[row_idx, col_idx]
            img_np = img.permute(1, 2, 0).numpy() * std + mean
            ax.imshow(np.clip(img_np, 0, 1))
            ax.set_title(f"True: {class_names[label]}\nPred: {class_names[pred]} ({prob:.2f})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=11)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    with open(os.path.join("results", "cnn_metrics.json"), "r") as f:
        results = json.load(f)

    plot_metrics_bar(results, "CNN Performance Across Clean & Perturbed Conditions", os.path.join("results", "cnn_metrics_bar.png"))
    plot_confusion_matrices(results, ["Clean", "JPEG (Q=30)", "Blur (r=1.0)", "Noise (std=0.10)"], "CNN Confusion Matrices", os.path.join("results", "cnn_confusion_matrices.png"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNN(image_size=32).to(device)
    model.load_state_dict(torch.load(os.path.join("results", "cnn_best.pt"), map_location=device, weights_only=True))
    test_paths, test_labels = get_file_lists(os.path.join("data", "test"))

    plot_sample_predictions(model, test_paths, test_labels, 32, device, "CNN Sample Predictions (Clean)", os.path.join("results", "cnn_preds_clean.png"))
    plot_sample_predictions(model, test_paths, test_labels, 32, device, "CNN Sample Predictions (Blur r=1.0)", os.path.join("results", "cnn_preds_blur.png"), perturbation_fn=gaussian_blur(1.0))
    print("Saved plots to results/")