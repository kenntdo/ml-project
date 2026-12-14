import torch
import torch.nn as nn

# Custom 3-layer CNN for binary classification (REAL vs. FAKE)
class CNN(nn.Module):
    def __init__(self, image_size=32, dropout=0.3):
        super().__init__()
        # Define a simple CNN architecture with 3 convolutional layers followed by fully connected layers
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            # Forces output to be 4x4 regardless of input size (assuming input is at least 32x32)
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Classifier head: flatten feature maps and output a single logit for binary classification
        flat_dim = 128 * 4 * 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)