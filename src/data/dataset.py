"""
Dataset pipeline and PyTorch DataLoader for class-conditional animal face generation.
"""

from pathlib import Path
from typing import Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from PIL import Image

CLASS_NAMES = ["cat", "dog", "wild"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 64

def get_transforms(image_size: int = IMAGE_SIZE, is_train: bool = True) -> transforms.Compose:
    """
    Builds the image transformation pipeline.
    
    Normalizes images to [-1, 1] range to match Generator tanh activation output.
    Applies gentle data augmentation (RandomHorizontalFlip) to prevent overfitting
    without destabilizing adversarial training dynamics.
    """
    transform_list = []
    if is_train:
        transform_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Scales [0, 1] -> [-1, 1]
        ])
    else:
        transform_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    return transforms.Compose(transform_list)

def get_dataloader(
    data_dir: str = "C:/Dev/conditional-gan-animal-faces/data/processed/afhq_64x64",
    batch_size: int = 128,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 4,
    shuffle: bool = True
) -> DataLoader:
    """
    Creates and returns a PyTorch DataLoader for AFHQ dataset.
    """
    transform = get_transforms(image_size=image_size, is_train=True)
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    return loader

if __name__ == "__main__":
    loader = get_dataloader(batch_size=64, num_workers=2)
    images, labels = next(iter(loader))
    print(f"Batch loaded successfully!")
    print(f"Images tensor shape: {images.shape}")
    print(f"Images value range: min={images.min().item():.2f}, max={images.max().item():.2f}")
    print(f"Labels tensor shape: {labels.shape}")
    print(f"Labels unique values: {labels.unique().tolist()}")
