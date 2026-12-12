import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNetClassifier(nn.Module):
    def __init__(self, image_size=224, dropout=0.3, freeze_backbone=False):
        super().__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)

        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 1),
        )

    def unfreeze_backbone(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)