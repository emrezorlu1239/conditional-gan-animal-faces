"""
Conditional Deep Convolutional Generative Adversarial Network (cDCGAN) - Discriminator.

References:
    1. Radford, A., Metz, L., & Chintala, S. (2015).
       Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.
       arXiv:1511.06434.
    2. Mirza, M., & Osindero, S. (2014).
       Conditional Generative Adversarial Nets.
       arXiv:1411.1784.
"""

import torch
import torch.nn as nn
from typing import Tuple
from src.models.generator import weights_init_normal


class ConditionalDiscriminator(nn.Module):
    """
    Class-Conditional Discriminator for 64x64 RGB animal face evaluation.
    
    Architecture Details:
        - Image input x: (B, 3, 64, 64)
        - Class label y embedded via nn.Embedding and spatially projected to (B, 1, 64, 64)
        - Concatenation: input channels = 3 (RGB) + 1 (class condition channel) = 4 channels
        - Strided Convolutions downsample from 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 -> 1x1
        - LeakyReLU activations with negative slope of 0.2 across all layers
        - Batch Normalization on intermediate layers (omitted on input and output per DCGAN conventions)
        - Outputs single scalar score (or logit) per sample.
    """
    def __init__(
        self,
        num_classes: int = 3,
        ndf: int = 64,
        channels: int = 3,
        image_size: int = 64
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ndf = ndf
        self.channels = channels
        self.image_size = image_size

        # Spatial class embedding: maps discrete class to a 1 x image_size x image_size channel
        self.label_embedding = nn.Embedding(num_classes, image_size * image_size)

        # Input channels: 3 RGB channels + 1 spatial condition channel = 4
        in_channels = channels + 1

        self.features = nn.Sequential(
            # Input: (in_channels) x 64 x 64 -> (ndf) x 32 x 32
            # Per DCGAN guidelines: No BatchNorm in the first layer of Discriminator
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # State: (ndf) x 32 x 32 -> (ndf * 2) x 16 x 16
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # State: (ndf * 2) x 16 x 16 -> (ndf * 4) x 8 x 8
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # State: (ndf * 4) x 8 x 8 -> (ndf * 8) x 4 x 4
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # State: (ndf * 8) x 4 x 4 -> 1 x 1 x 1
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False)
        )

        self.apply(weights_init_normal)

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for discriminator.
        
        Args:
            img: Image batch tensor of shape (B, channels, 64, 64)
            labels: Integer class tensor of shape (B,)
            
        Returns:
            Real/Fake logit tensor of shape (B, 1)
        """
        batch_size = img.size(0)
        # Generate spatial 1x64x64 condition map for each sample in batch
        label_map = self.label_embedding(labels).view(batch_size, 1, self.image_size, self.image_size)

        # Concatenate RGB image and condition map along channel axis
        disc_input = torch.cat([img, label_map], dim=1)  # (B, 4, 64, 64)

        out = self.features(disc_input)
        return out.view(batch_size, 1)  # (B, 1)


if __name__ == "__main__":
    netD = ConditionalDiscriminator(num_classes=3, ndf=64, channels=3, image_size=64)
    dummy_x = torch.randn(4, 3, 64, 64)
    dummy_y = torch.tensor([0, 1, 2, 0])
    out = netD(dummy_x, dummy_y)
    print(f"Discriminator forward pass success! Output shape: {out.shape}")
