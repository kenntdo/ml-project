import os
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

LABEL_MAP = {"REAL": 0, "FAKE": 1}

class CIFAKEDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None, perturbation_fn=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.perturbation_fn = perturbation_fn

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img = Image.open(self.file_paths[idx]).convert("RGB")
        if self.perturbation_fn is not None:
            img = self.perturbation_fn(img)
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label

def get_file_lists(root_dir):
    paths, labels = [], []
    for class_name, label_idx in LABEL_MAP.items():
        class_dir = os.path.join(root_dir, class_name)
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label_idx)
    return paths, labels

def get_dataloaders(data_dir="data", img_size=32, batch_size=128, num_workers=2):
    train_paths, train_labels = get_file_lists(os.path.join(data_dir, "train"))
    test_paths, test_labels = get_file_lists(os.path.join(data_dir, "test"))

    # Deterministic 85/15 split shared by both team members
    tr_paths, val_paths, tr_labels, val_labels = train_test_split(
        train_paths, train_labels, test_size=0.15, stratify=train_labels, random_state=42
    )

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        CIFAKEDataset(tr_paths, tr_labels, transform=transform),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        CIFAKEDataset(val_paths, val_labels, transform=transform),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        CIFAKEDataset(test_paths, test_labels, transform=transform),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader, (test_paths, test_labels)