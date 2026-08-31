"""
Comprehensive evaluation script for Conditional DCGAN.

Generates:
    1. Class-specific synthetic image grids (Cat, Dog, Wild).
    2. Side-by-side conditional class comparison grid.
    3. Fréchet Inception Distance (FID) score calculation between real AFHQ images
       and synthetic conditional generation.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets, models
import torchvision.utils as vutils
import numpy as np
from scipy import linalg
from tqdm import tqdm
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.generator import ConditionalGenerator
from src.data.dataset import CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE, get_transforms


class InceptionV3FeatureExtractor(nn.Module):
    """
    InceptionV3 feature extractor for FID score computation.
    Extracts 2048-dimensional pool3 features.
    """
    def __init__(self) -> None:
        super().__init__()
        weights = models.Inception_V3_Weights.DEFAULT
        inception = models.inception_v3(weights=weights)
        inception.eval()
        self.inception = inception
        # Up-sample 64x64 to 299x299 expected by InceptionV3
        self.resize = transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BILINEAR)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is in range [-1, 1], convert to [0, 1] then normalize to ImageNet stats
        x = (x + 1.0) / 2.0
        x = self.resize(x)
        # Standard ImageNet normalization for Inception
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        
        # Forward through Inception up to pre-aux and final pool
        # Inception V3 internal layers
        x = self.inception.Conv2d_1a_3x3(x)
        x = self.inception.Conv2d_2a_3x3(x)
        x = self.inception.Conv2d_2b_3x3(x)
        x = self.inception.maxpool1(x)
        x = self.inception.Conv2d_3b_1x1(x)
        x = self.inception.Conv2d_4a_3x3(x)
        x = self.inception.maxpool2(x)
        x = self.inception.Mixed_5b(x)
        x = self.inception.Mixed_5c(x)
        x = self.inception.Mixed_5d(x)
        x = self.inception.Mixed_6a(x)
        x = self.inception.Mixed_6b(x)
        x = self.inception.Mixed_6c(x)
        x = self.inception.Mixed_6d(x)
        x = self.inception.Mixed_6e(x)
        x = self.inception.Mixed_7a(x)
        x = self.inception.Mixed_7b(x)
        x = self.inception.Mixed_7c(x)
        x = self.inception.avgpool(x)
        features = torch.flatten(x, 1)
        return features


def calculate_frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6) -> float:
    """
    Numpy implementation of the Fréchet Distance.
    FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        print("[WARN] FID calculation produced singular product; adding epsilon.")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            print(f"[WARN] Imaginary component {m} in FID calculation.")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def evaluate_model(checkpoint_path: str = None, num_fid_samples: int = 1000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running evaluation on {device}...")

    if checkpoint_path is None:
        checkpoint_path = str(PROJECT_ROOT / "models/checkpoints/cgan_epoch_035.pt")

    print(f"[INFO] Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 1. Load Generator
    config = checkpoint.get("config", {"num_classes": 3, "latent_dim": 100, "embed_dim": 32})
    netG = ConditionalGenerator(
        num_classes=config["num_classes"],
        latent_dim=config["latent_dim"],
        embed_dim=config["embed_dim"],
        ngf=64,
        channels=3
    ).to(device)
    netG.load_state_dict(checkpoint["netG_state_dict"])
    netG.eval()

    samples_dir = PROJECT_ROOT / "results/samples"
    metrics_dir = PROJECT_ROOT / "results/metrics"
    samples_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate Class-Specific Sample Grids (64 images per class)
    torch.manual_seed(42)
    print("\n[INFO] Generating high-quality class-specific sample grids...")
    for class_id, class_name in enumerate(CLASS_NAMES):
        noise = torch.randn(64, config["latent_dim"], device=device)
        labels = torch.full((64,), class_id, dtype=torch.long, device=device)
        with torch.no_grad():
            fakes = netG(noise, labels).cpu()
            fakes = (fakes + 1.0) / 2.0  # Denormalize to [0, 1]
            grid_file = samples_dir / f"class_{class_name}_grid.png"
            vutils.save_image(fakes, str(grid_file), nrow=8, padding=2)
            print(f"Saved {class_name} 8x8 grid: {grid_file}")

    # 3. Generate Side-by-Side Conditional Comparison Grid (3 classes x 10 samples)
    noise_shared = torch.randn(10, config["latent_dim"], device=device)
    comparison_images = []
    for class_id in range(NUM_CLASSES):
        labels = torch.full((10,), class_id, dtype=torch.long, device=device)
        with torch.no_grad():
            fakes = netG(noise_shared, labels).cpu()
            fakes = (fakes + 1.0) / 2.0
            comparison_images.append(fakes)
    comparison_tensor = torch.cat(comparison_images, dim=0)  # (30, 3, 64, 64)
    comp_file = samples_dir / "conditional_generation_comparison.png"
    vutils.save_image(comparison_tensor, str(comp_file), nrow=10, padding=2)
    print(f"Saved conditional comparison grid: {comp_file}")

    # 4. Compute Fréchet Inception Distance (FID)
    print(f"\n[INFO] Computing FID Score on {num_fid_samples} Real vs Synthetic images...")
    feature_extractor = InceptionV3FeatureExtractor().to(device)
    feature_extractor.eval()

    # (a) Extract Real Features
    raw_data_dir = PROJECT_ROOT / "data/processed/afhq_64x64"
    transform = get_transforms(image_size=64, is_train=False)
    full_dataset = datasets.ImageFolder(root=str(raw_data_dir), transform=transform)
    
    # Subsample indices for fast evaluation
    indices = np.random.RandomState(42).choice(len(full_dataset), num_fid_samples, replace=False)
    real_subset = Subset(full_dataset, indices)
    real_loader = DataLoader(real_subset, batch_size=64, shuffle=False, num_workers=2)

    real_features_list = []
    with torch.no_grad():
        for imgs, _ in tqdm(real_loader, desc="Extracting Real Features"):
            imgs = imgs.to(device)
            feats = feature_extractor(imgs).cpu().numpy()
            real_features_list.append(feats)
    real_features = np.concatenate(real_features_list, axis=0)

    # (b) Extract Fake Features
    fake_features_list = []
    batch_size = 64
    num_batches = int(np.ceil(num_fid_samples / batch_size))
    with torch.no_grad():
        for b in tqdm(range(num_batches), desc="Generating & Extracting Fake Features"):
            curr_bs = min(batch_size, num_fid_samples - b * batch_size)
            noise = torch.randn(curr_bs, config["latent_dim"], device=device)
            labels = torch.randint(0, NUM_CLASSES, (curr_bs,), dtype=torch.long, device=device)
            fakes = netG(noise, labels)
            feats = feature_extractor(fakes).cpu().numpy()
            fake_features_list.append(feats)
    fake_features = np.concatenate(fake_features_list, axis=0)

    # (c) Compute Statistics and FID
    mu_real, sigma_real = np.mean(real_features, axis=0), np.cov(real_features, rowvar=False)
    mu_fake, sigma_fake = np.mean(fake_features, axis=0), np.cov(fake_features, rowvar=False)

    fid_score = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
    print(f"\n==========================================")
    print(f" [RESULT] Fréchet Inception Distance (FID): {fid_score:.2f}")
    print(f"==========================================")

    # 5. Save Evaluation Metrics JSON
    eval_results = {
        "checkpoint_evaluated": Path(checkpoint_path).name,
        "fid_score": round(fid_score, 2),
        "num_fid_samples": num_fid_samples,
        "classes": CLASS_NAMES,
        "image_resolution": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "device": str(device)
    }

    eval_json_path = metrics_dir / "evaluation_metrics.json"
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)
    print(f"[INFO] Evaluation metrics saved to: {eval_json_path}")


if __name__ == "__main__":
    evaluate_model()
