"""
Conditional Deep Convolutional Generative Adversarial Network (cDCGAN) - Generator.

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


def weights_init_normal(m: nn.Module) -> None:
    """
    Initializes network weights following the DCGAN paper recommendations:
    - Convolutional and ConvTranspose layers: Normal distribution (mean=0.0, std=0.02)
    - BatchNorm layers: Normal distribution (mean=1.0, std=0.02) for weights, 0.0 for bias.
    """
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class ConditionalGenerator(nn.Module):
    """
    Class-Conditional Generator for 64x64 RGB animal face synthesis.
    
    Architecture Details:
        - Latent noise vector z (dimension = latent_dim, e.g., 100)
        - Class label y embedded via nn.Embedding into embed_dim (e.g., 32)
        - Concatenation: input_dim = latent_dim + embed_dim (e.g., 132)
        - Transposed Convolutions upsample from 1x1 -> 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        - Batch Normalization and ReLU activations throughout the hidden layers
        - Tanh activation in the output layer to project pixel values to [-1, 1]
    """
    def __init__(
        self,
        num_classes: int = 3,
        latent_dim: int = 100,
        embed_dim: int = 32,
        ngf: int = 64,
        channels: int = 3
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.ngf = ngf
        self.channels = channels

        # Embedding layer for class condition
        self.label_embedding = nn.Embedding(num_classes, embed_dim)

        in_channels = latent_dim + embed_dim

        self.main = nn.Sequential(
            # Input is concatenated [z, y_emb] (in_channels x 1 x 1) -> (ngf * 8 x 4 x 4)
            nn.ConvTranspose2d(in_channels, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            # State: (ngf * 8) x 4 x 4 -> (ngf * 4) x 8 x 8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # State: (ngf * 4) x 8 x 8 -> (ngf * 2) x 16 x 16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # State: (ngf * 2) x 16 x 16 -> (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # State: (ngf) x 32 x 32 -> (channels) x 64 x 64
            nn.ConvTranspose2d(ngf, channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )

        self.apply(weights_init_normal)

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for generator.
        
        Args:
            noise: Random Gaussian noise tensor of shape (B, latent_dim) or (B, latent_dim, 1, 1)
            labels: Integer class tensor of shape (B,)
            
        Returns:
            Generated synthetic image batch of shape (B, channels, 64, 64) with values in [-1, 1]
        """
        if noise.dim() == 2:
            noise = noise.unsqueeze(2).unsqueeze(3)  # (B, latent_dim, 1, 1)

        # Obtain label embedding and reshape to match spatial dimensions (B, embed_dim, 1, 1)
        label_emb = self.label_embedding(labels).unsqueeze(2).unsqueeze(3)

        # Concatenate latent noise and label embedding along channel dimension
        gen_input = torch.cat([noise, label_emb], dim=1)  # (B, latent_dim + embed_dim, 1, 1)

        return self.main(gen_input)


if __name__ == "__main__":
    from torchinfo import summary
    netG = ConditionalGenerator(num_classes=3, latent_dim=100, embed_dim=32, ngf=64, channels=3)
    dummy_z = torch.randn(4, 100)
    dummy_y = torch.tensor([0, 1, 2, 0])
    out = netG(dummy_z, dummy_y)
    print(f"Generator forward pass success! Output shape: {out.shape}")
