import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import CIFAKEDataset
from src.perturbations import jpeg_compression, gaussian_blur, gaussian_noise

@torch.no_grad()
def predict_probs(model, dataloader, device):
    model.eval()
    all_probabilities, all_labels = [], []
    for images, labels in dataloader:
        images = images.to(device)
        logits = model(images).squeeze(1)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        all_probabilities.extend(probabilities)
        all_labels.extend(labels.numpy())
    return np.array(all_probabilities), np.array(all_labels, dtype=int)

def compute_metrics(probabilities, labels, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "f1": float(f1_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions),
    }

def evaluate_all_conditions(model, test_paths, test_labels, image_size, device, batch_size=128):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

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
        "Noise (std=0.10)": gaussian_noise(0.10),
    }

    results = {}
    for name, pert_fn in conditions.items():
        dataset = CIFAKEDataset(test_paths, test_labels, transform=transform, perturbation_fn=pert_fn)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        probabilities, labels = predict_probs(model, loader, device)
        metrics = compute_metrics(probabilities, labels)
        metrics["probabilities"] = probabilities
        metrics["labels"] = labels
        results[name] = metrics
        print(f"{name:18s} | F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")

    return results