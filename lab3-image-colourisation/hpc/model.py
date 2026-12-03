import torch
import torch.nn as nn


class ColorizationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.enc2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.bottleneck = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.dec3 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.dec1 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.output = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        e1 = self.relu(self.enc1(x))
        p1 = self.pool(e1)
        e2 = self.relu(self.enc2(p1))
        p2 = self.pool(e2)
        e3 = self.relu(self.enc3(p2))
        p3 = self.pool(e3)
        b = self.relu(self.bottleneck(p3))
        d3 = self.upsample(b)
        d3 = self.relu(self.dec3(d3))
        d2 = self.upsample(d3)
        d2 = self.relu(self.dec2(d2))
        d1 = self.upsample(d2)
        d1 = self.relu(self.dec1(d1))
        return torch.tanh(self.output(d1))
