import os
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Map folder names to binary labels
LABEL_MAP = {"REAL": 0, "FAKE": 1}

# Custom PyTorch dataset for loading CIFAKE images
class CIFAKEDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None, perturbation_fn=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.perturbation_fn = perturbation_fn

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load the image and convert it to RGB
        image = Image.open(self.file_paths[idx]).convert("RGB")
        # Apply perturbation function if provided (e.g., JPEG compression, blur, noise)
        if self.perturbation_fn is not None:
            image = self.perturbation_fn(image)
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label

# Collects all image file paths and their corresponding labels from the dataset directory
def get_file_lists(root_dir):
    paths = []
    labels = []
    for class_name, label_idx in LABEL_MAP.items():
        class_dir = os.path.join(root_dir, class_name)
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label_idx)
    return paths, labels

# Builds train, validation, and test DataLoaders with appropriate transformations
def get_dataloaders(data_dir="data", image_size=32, batch_size=128, num_workers=2):
    train_paths, train_labels = get_file_lists(os.path.join(data_dir, "train"))
    test_paths, test_labels = get_file_lists(os.path.join(data_dir, "test"))

    # Deterministic 85/15 split shared by both team members
    tr_paths, val_paths, tr_labels, val_labels = train_test_split(train_paths, train_labels, test_size=0.15, stratify=train_labels, random_state=42)

    # Resize images, convert to tensor, and normalize using ImageNet mean and std
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_set = CIFAKEDataset(tr_paths, tr_labels, transform=transform)
    val_set = CIFAKEDataset(val_paths, val_labels, transform=transform)
    test_set = CIFAKEDataset(test_paths, test_labels, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, (test_paths, test_labels)