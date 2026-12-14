import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

# Make sure imports from models/ and src/ work when running this file directly
sys.path.append(".")
from models.model_cnn import CNN
from models.model_resnet import ResNetClassifier
from src.dataset import CIFAKEDataset, get_file_lists
from src.perturbations import gaussian_blur

# Plots side-by-side F1 and ROC-AUC bars for a single model across all conditions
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

    # Put the exact score value on top of each bar
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# Compares Custom CNN vs. ResNet-18 side-by-side on a chosen metric (F1 or ROC-AUC)
def plot_model_comparison(cnn_results, resnet_results, metric_key, metric_label, title, save_path):
    conditions = list(cnn_results.keys())
    cnn_scores = [cnn_results[c][metric_key] for c in conditions]
    resnet_scores = [resnet_results[c][metric_key] for c in conditions]

    x = np.arange(len(conditions))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width / 2, cnn_scores, width, label="Custom CNN (32x32)")
    bars2 = ax.bar(x + width / 2, resnet_scores, width, label="ResNet-18 (64x64)")

    ax.set_ylabel(metric_label)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=30, ha="right")
    ax.set_ylim(0, 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# Plots a 2x2 grid of confusion matrices for 4 selected test conditions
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

        # Switch text color to white on darker cells so numbers stay readable
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# Grabs 4 correct and 4 incorrect test predictions and displays them in a 2x4 grid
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_paths, test_labels = get_file_lists(os.path.join("data", "test"))

    # Model configs: (file prefix, chart label, model builder, input size)
    models_config = [
        ("cnn", "CNN", lambda: CNN(image_size=32), 32),
        ("resnet", "ResNet-18", lambda: ResNetClassifier(image_size=64), 64),
    ]

    loaded_results = {}
    for prefix, display_name, model_fn, img_size in models_config:
        metrics_path = os.path.join("results", f"{prefix}_metrics.json")
        weights_path = os.path.join("results", f"{prefix}_best.pt")

        if not os.path.exists(metrics_path):
            print(f"Skipping {display_name} ({metrics_path} not found yet)")
            continue

        with open(metrics_path, "r") as f:
            results = json.load(f)
        loaded_results[prefix] = results

        # Generate bar chart and confusion matrices from saved JSON metrics
        plot_metrics_bar(
            results,
            f"{display_name} Performance Across Clean & Perturbed Conditions",
            os.path.join("results", f"{prefix}_metrics_bar.png"),
        )
        plot_confusion_matrices(
            results,
            ["Clean", "JPEG (Q=30)", "Blur (r=1.0)", "Noise (std=0.10)"],
            f"{display_name} Confusion Matrices",
            os.path.join("results", f"{prefix}_confusion_matrices.png"),
        )

        # Only generate sample prediction grids if the trained .pt weights are present locally
        if os.path.exists(weights_path):
            model = model_fn().to(device)
            model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
            plot_sample_predictions(
                model, test_paths, test_labels, img_size, device,
                f"{display_name} Sample Predictions (Clean)",
                os.path.join("results", f"{prefix}_preds_clean.png"),
            )
            plot_sample_predictions(
                model, test_paths, test_labels, img_size, device,
                f"{display_name} Sample Predictions (Blur r=1.0)",
                os.path.join("results", f"{prefix}_preds_blur.png"),
                perturbation_fn=gaussian_blur(1.0),
            )
            
    # Generate side-by-side CNN vs. ResNet-18 plots once both JSON files exist
    if "cnn" in loaded_results and "resnet" in loaded_results:
        plot_model_comparison(
            loaded_results["cnn"], loaded_results["resnet"],
            "f1", "F1 Score",
            "Custom CNN vs. ResNet-18 — F1 Score Comparison",
            os.path.join("results", "comparison_f1.png"),
        )
        plot_model_comparison(
            loaded_results["cnn"], loaded_results["resnet"],
            "roc_auc", "ROC-AUC",
            "Custom CNN vs. ResNet-18 — ROC-AUC Comparison",
            os.path.join("results", "comparison_auc.png"),
        )

    print("Saved plots to results/")