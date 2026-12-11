import copy
import os
import numpy as np
import torch
import torch.nn as nn

from models.model_cnn import CNN
from src.dataset import get_dataloaders
from src.metrics import evaluate_all_conditions, save_results

torch.manual_seed(0)
np.random.seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        if batch_idx % 100 == 0:
            print(f"  batch {batch_idx}/{len(loader)} | loss: {loss.item():.4f}")
    return total_loss / len(loader.dataset)


def eval_loss_acc(model, loader, criterion, device, threshold=0.5):
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()
            correct += (preds == labels).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    data_dir = "data"
    image_size = 32
    batch_size = 128
    epochs = 10
    lr = 1e-3

    train_loader, val_loader, _, (test_paths, test_labels) = get_dataloaders(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0,
    )

    model = CNN(image_size=image_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    checkpoint_path = os.path.join("results", "cnn_best.pt")

    if os.path.exists(checkpoint_path):
        print(f"Loading existing weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    else:
        best_val_loss = float("inf")
        best_weights = copy.deepcopy(model.state_dict())

        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = eval_loss_acc(model, val_loader, criterion, device)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())

            print(
                f"Epoch {epoch}/{epochs} | "
                f"train loss: {train_loss:.4f} | "
                f"val loss: {val_loss:.4f} | "
                f"val acc: {val_acc:.4f}"
            )

        model.load_state_dict(best_weights)
        os.makedirs("results", exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    print("\nEvaluating best CNN across clean and perturbed test conditions:")
    results = evaluate_all_conditions(
        model=model,
        test_paths=test_paths,
        test_labels=test_labels,
        image_size=image_size,
        device=device,
        batch_size=batch_size,
    )
    save_results(results, os.path.join("results", "cnn_metrics.json"))


if __name__ == "__main__":
    main()