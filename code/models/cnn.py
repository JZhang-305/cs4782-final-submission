import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, base_filters, in_channels, num_classes=10, dropout=0.7):
        super().__init__()
        c1, c2, c3, c4 = base_filters, base_filters * 2, base_filters * 4, base_filters * 8

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )

        spatial = 4 if in_channels == 3 else 1
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4 * spatial, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
        

def CNN_lc(in_channels=3, **kwargs):
    return CNN(base_filters=8, in_channels=in_channels, **kwargs)

def CNN_mc(in_channels=3, **kwargs):
    return CNN(base_filters=16, in_channels=in_channels, **kwargs)

def CNN_hc(in_channels=3, **kwargs):
    return CNN(base_filters=32, in_channels=in_channels, **kwargs)
