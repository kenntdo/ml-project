import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# Pretrained ResNet-18 for binary classification (REAL vs. FAKE)
class ResNetClassifier(nn.Module):
    def __init__(self, image_size=224, dropout=0.3, freeze_backbone=False):
        super().__init__()
        # Load the pretrained ResNet-18 model with default ImageNet weights
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Optionally freeze the backbone (all layers except the final fully connected layer)
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        # Replace the final fully connected layer to output a single logit for binary classification
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 1),
        )

    # Unfreeze the backbone for fine-tuning after initial training
    def unfreeze_backbone(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)