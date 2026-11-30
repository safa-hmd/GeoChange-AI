
import torch
import torch.nn as nn


# Basic convolution block
class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# Siamese U-Net
class SiameseUNet(nn.Module):

    def __init__(self):
        super().__init__()

        # Shared Encoder
        self.enc1 = DoubleConv(3, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(kernel_size=2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        # Output layer
        self.out = nn.Conv2d(16, 1, kernel_size=1)

    def encode(self, x):

        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        x5 = self.bottleneck(self.pool(x4))

        return x1, x2, x3, x4, x5

    def forward(self, image_A, image_B):

        # Extract features from both images
        features_A = self.encode(image_A)
        features_B = self.encode(image_B)

        # Calculate absolute differences
        differences = [
            torch.abs(a - b)
            for a, b in zip(features_A, features_B)
        ]

        d1, d2, d3, d4, d5 = differences

        # Decoder
        x = self.up4(d5)
        x = torch.cat([x, d4], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        x = torch.cat([x, d3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, d2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, d1], dim=1)
        x = self.dec1(x)

        # Raw prediction (logits)
        return self.out(x)
