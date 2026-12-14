import json
import os
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import CIFAKEDataset
from src.perturbations import jpeg_compression, gaussian_blur, gaussian_noise

# Runs the model on a DataLoader and returns predicted probabilities and true labels
def predict_probs(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels, dtype=int)

# Computes F1 score, ROC-AUC, and confusion matrix from predicted probabilities
def compute_metrics(probs, labels, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    f1 = f1_score(labels, preds)
    roc_auc = roc_auc_score(labels, probs)
    cm = confusion_matrix(labels, preds)
    return f1, roc_auc, cm

# Evaluates the model on clean test images and each perturbation level
def evaluate_all_conditions(model, test_paths, test_labels, image_size, device, batch_size=128):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # All 10 test conditions (clean + 3 levels each of JPEG, blur, and noise)
    conditions = {
        "Clean": None,
        "JPEG (Q=85)": jpeg_compression(85),
        "JPEG (Q=60)": jpeg_compression(60),
        "JPEG (Q=30)": jpeg_compression(30),
        "Blur (r=0.5)": gaussian_blur(0.5),
        "Blur (r=1.0)": gaussian_blur(1.0),
        "Blur (r=1.5)": gaussian_blur(1.5),
        "Noise (std=0.02)": gaussian_noise(0.02),
        "Noise (std=0.05)": gaussian_noise(0.05),
        "Noise (std=0.10)": gaussian_noise(0.10)
    }

    results = {}
    for name, fn in conditions.items():
        test_set = CIFAKEDataset(test_paths, test_labels, transform=transform, perturbation_fn=fn)
        loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
        probs, labels = predict_probs(model, loader, device)
        f1, roc_auc, cm = compute_metrics(probs, labels)
        results[name] = {"f1": float(f1), "roc_auc": float(roc_auc), "confusion_matrix": cm.tolist()}
        print(f"{name} - F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")
    return results

# Saves the evaluation dictionary to a JSON file in results/
def save_results(results, save_path):
    os.makedirs("results", exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics to {save_path}")