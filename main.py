import argparse
import copy
import os
import numpy as np
import torch
import torch.nn as nn
from models.model_cnn import CNN
from models.model_resnet import ResNetClassifier
from src.dataset import get_dataloaders
from src.metrics import evaluate_all_conditions, save_results

# Set seeds so results stay consistent across runs
torch.manual_seed(0)
np.random.seed(0)

# Use GPU if available, otherwise fall back to CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Runs one full pass over the training set
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    use_amp = (device == "cuda") and (scaler is not None)

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Clear old gradients before computing new ones
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

        # Backprop and update weights (using scaler if mixed precision is on)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        if batch_idx % 100 == 0:
            print(f"  batch {batch_idx}/{len(loader)} - loss: {loss.item():.4f}")
    return total_loss / len(loader.dataset)

# Checks validation loss and accuracy without updating model weights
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

            # Turn raw logits into 0/1 predictions using sigmoid
            preds = (torch.sigmoid(logits) >= threshold).float()
            correct += (preds == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    # Let us pick which model to run from the terminal (--model cnn or resnet)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet"], default="cnn")
    args = parser.parse_args()

    data_dir = "data"
    batch_size = 128

    if args.model == "cnn":
        # Custom 3-layer CNN setup
        image_size = 32
        epochs = 10
        lr = 1e-3
        model = CNN(image_size=image_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        # ResNet-18 setup: freeze backbone first and only train the last layer
        image_size = 64
        epochs = 10
        warmup_epochs = 2
        model = ResNetClassifier(image_size=image_size, freeze_backbone=True).to(device)
        optimizer = torch.optim.Adam(model.model.fc.parameters(), lr=1e-3)

    train_loader, val_loader, _, (test_paths, test_labels) = get_dataloaders(
        data_dir=data_dir, image_size=image_size, batch_size=batch_size, num_workers=0
    )

    # Binary cross-entropy loss (handles sigmoid internally)
    criterion = nn.BCEWithLogitsLoss()
    checkpoint_path = os.path.join("results", f"{args.model}_best.pt")

    # If we already have saved weights, load them instead of retraining
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    else:
        best_val_loss = float("inf")
        best_weights = copy.deepcopy(model.state_dict())

        for epoch in range(1, epochs + 1):
            # After warmup, unfreeze the whole ResNet and drop lr for fine-tuning
            if args.model == "resnet" and epoch == warmup_epochs + 1:
                print("Unfreezing ResNet backbone for full fine-tuning...")
                model.unfreeze_backbone()
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

            tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = eval_loss_acc(model, val_loader, criterion, device)

            # Keep a copy of whichever epoch had the lowest validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())

            print(f"Epoch {epoch}/{epochs} - train loss: {tr_loss:.4f}, val loss: {val_loss:.4f}, val acc: {val_acc:.4f}")

        # Load the best weights back in and save them to disk
        model.load_state_dict(best_weights)
        os.makedirs("results", exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    # Test on clean + perturbed images and save all metrics to json
    print(f"\nEvaluating {args.model.upper()} on test conditions:")
    results = evaluate_all_conditions(model, test_paths, test_labels, image_size, device, batch_size=batch_size)
    save_results(results, os.path.join("results", f"{args.model}_metrics.json"))


if __name__ == "__main__":
    main()