"""
Adversarial training script for Class-Conditional DCGAN on AFHQ animal faces.

Key Techniques Implemented:
    - Non-saturating Generator loss: max log D(G(z, y), y)
    - One-sided label smoothing on real targets (0.9 instead of 1.0) to stabilize D
    - Adam optimizer with Radford et al. (2015) DCGAN hyperparameters (lr=0.0002, beta1=0.5, beta2=0.999)
    - Fixed validation noise and labels for visual tracking across epochs
    - Comprehensive loss logging, metric plotting, and model checkpointing
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.generator import ConditionalGenerator
from src.models.discriminator import ConditionalDiscriminator
from src.data.dataset import get_dataloader, CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE


def train_cgan(
    data_dir: str = str(PROJECT_ROOT / "data/processed/afhq_64x64"),
    epochs: int = 35,
    batch_size: int = 128,
    latent_dim: int = 100,
    embed_dim: int = 32,
    lr: float = 0.0002,
    beta1: float = 0.5,
    beta2: float = 0.999,
    num_workers: int = 4,
    save_interval: int = 5,
    sample_interval: int = 1
) -> Dict[str, List[float]]:
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Initializing training on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Output directories
    checkpoints_dir = PROJECT_ROOT / "models/checkpoints"
    samples_dir = PROJECT_ROOT / "results/samples"
    metrics_dir = PROJECT_ROOT / "results/metrics"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. DataLoader
    dataloader = get_dataloader(data_dir=data_dir, batch_size=batch_size, num_workers=num_workers)
    num_batches = len(dataloader)
    print(f"[INFO] Dataset loaded: {len(dataloader.dataset)} images across {NUM_CLASSES} classes ({num_batches} batches/epoch).")

    # 2. Networks
    netG = ConditionalGenerator(num_classes=NUM_CLASSES, latent_dim=latent_dim, embed_dim=embed_dim, ngf=64, channels=3).to(device)
    netD = ConditionalDiscriminator(num_classes=NUM_CLASSES, ndf=64, channels=3, image_size=IMAGE_SIZE).to(device)

    # 3. Loss & Optimizers
    criterion = nn.BCEWithLogitsLoss()

    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, beta2))
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, beta2))

    # 4. Fixed Validation Latent Vectors for progress evaluation
    # Generate 8 samples for each of the 3 classes (24 samples in total, 3 rows x 8 cols)
    samples_per_class = 8
    fixed_noise = torch.randn(NUM_CLASSES * samples_per_class, latent_dim, device=device)
    fixed_labels = torch.tensor(
        [c for c in range(NUM_CLASSES) for _ in range(samples_per_class)],
        dtype=torch.long,
        device=device
    )

    # Metrics history
    history = {
        "epoch": [],
        "d_loss": [],
        "g_loss": [],
        "d_real_score": [],
        "d_fake_score": [],
        "epoch_time_sec": []
    }

    print("\n[INFO] Starting adversarial training loop...")
    start_total_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        epoch_d_real = 0.0
        epoch_d_fake = 0.0

        netG.train()
        netD.train()

        for i, (real_images, real_labels) in enumerate(dataloader):
            curr_batch_size = real_images.size(0)
            real_images = real_images.to(device)
            real_labels = real_labels.to(device)

            # Target labels: Real (0.9 with one-sided label smoothing), Fake (0.0)
            real_target = torch.full((curr_batch_size, 1), 0.9, dtype=torch.float, device=device)
            fake_target = torch.full((curr_batch_size, 1), 0.0, dtype=torch.float, device=device)

            # -------------------------------------------------------------
            # (1) Update Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            # -------------------------------------------------------------
            optimizerD.zero_grad()

            # Pass real batch
            d_real_logits = netD(real_images, real_labels)
            loss_d_real = criterion(d_real_logits, real_target)

            # Pass fake batch
            noise = torch.randn(curr_batch_size, latent_dim, device=device)
            # Random class labels for fake images
            fake_labels = torch.randint(0, NUM_CLASSES, (curr_batch_size,), dtype=torch.long, device=device)
            fake_images = netG(noise, fake_labels)

            d_fake_logits = netD(fake_images.detach(), fake_labels)
            loss_d_fake = criterion(d_fake_logits, fake_target)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizerD.step()

            # -------------------------------------------------------------
            # (2) Update Generator: maximize log(D(G(z)))
            # -------------------------------------------------------------
            optimizerG.zero_grad()

            # Generator attempts to fool D (target is real = 1.0)
            gen_target = torch.full((curr_batch_size, 1), 1.0, dtype=torch.float, device=device)
            d_fake_for_g = netD(fake_images, fake_labels)
            loss_g = criterion(d_fake_for_g, gen_target)

            loss_g.backward()
            optimizerG.step()

            # Record batch metrics
            epoch_d_loss += loss_d.item()
            epoch_g_loss += loss_g.item()
            epoch_d_real += torch.sigmoid(d_real_logits).mean().item()
            epoch_d_fake += torch.sigmoid(d_fake_logits).mean().item()

        # Epoch averages
        avg_d_loss = epoch_d_loss / num_batches
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_real = epoch_d_real / num_batches
        avg_d_fake = epoch_d_fake / num_batches
        epoch_duration = time.time() - epoch_start

        history["epoch"].append(epoch)
        history["d_loss"].append(avg_d_loss)
        history["g_loss"].append(avg_g_loss)
        history["d_real_score"].append(avg_d_real)
        history["d_fake_score"].append(avg_d_fake)
        history["epoch_time_sec"].append(epoch_duration)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Loss_D: {avg_d_loss:.4f} | Loss_G: {avg_g_loss:.4f} | "
            f"D(x): {avg_d_real:.4f} | D(G(z)): {avg_d_fake:.4f} | "
            f"Time: {epoch_duration:.2f}s"
        )

        # Generate & save sample images with fixed noise
        if epoch % sample_interval == 0 or epoch == epochs:
            netG.eval()
            with torch.no_grad():
                sample_fakes = netG(fixed_noise, fixed_labels).detach().cpu()
                # Denormalize from [-1, 1] to [0, 1]
                sample_fakes = (sample_fakes + 1) / 2.0
                sample_path = samples_dir / f"epoch_{epoch:03d}.png"
                vutils.save_image(sample_fakes, str(sample_path), nrow=samples_per_class, padding=2)

        # Save checkpoint periodically & latest
        if epoch % save_interval == 0 or epoch == epochs:
            checkpoint_path = checkpoints_dir / f"cgan_epoch_{epoch:03d}.pt"
            torch.save({
                "epoch": epoch,
                "netG_state_dict": netG.state_dict(),
                "netD_state_dict": netD.state_dict(),
                "optimizerG_state_dict": optimizerG.state_dict(),
                "optimizerD_state_dict": optimizerD.state_dict(),
                "history": history,
                "config": {
                    "num_classes": NUM_CLASSES,
                    "latent_dim": latent_dim,
                    "embed_dim": embed_dim,
                    "image_size": IMAGE_SIZE,
                    "class_names": CLASS_NAMES
                }
            }, str(checkpoint_path))
            
            # Also save latest checkpoint pointer
            torch.save(checkpoint_path, str(checkpoints_dir / "latest_checkpoint.pt"))

    total_training_time = time.time() - start_total_time
    print(f"\n[SUCCESS] Training completed in {total_training_time / 60:.2f} minutes!")

    # 5. Save Training Metrics JSON
    metrics_file = metrics_dir / "training_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump({
            "total_epochs": epochs,
            "total_time_seconds": total_training_time,
            "final_d_loss": history["d_loss"][-1],
            "final_g_loss": history["g_loss"][-1],
            "final_d_real": history["d_real_score"][-1],
            "final_d_fake": history["d_fake_score"][-1],
            "history": history
        }, f, indent=2)
    print(f"[INFO] Metrics saved to {metrics_file}")

    # 6. Plot & Save Loss Curves
    plot_path = metrics_dir / "training_loss_curves.png"
    plt.figure(figsize=(12, 5), dpi=150)
    
    # Subplot 1: Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["d_loss"], label="Discriminator Loss", color="#E63946", lw=2)
    plt.plot(history["epoch"], history["g_loss"], label="Generator Loss", color="#1D3557", lw=2)
    plt.xlabel("Epoch", fontsize=11, fontweight="bold")
    plt.ylabel("Loss", fontsize=11, fontweight="bold")
    plt.title("Adversarial Loss Curves", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True)

    # Subplot 2: D(x) and D(G(z)) accuracy / confidence
    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["d_real_score"], label="D(Real) Score", color="#2A9D8F", lw=2)
    plt.plot(history["epoch"], history["d_fake_score"], label="D(Fake) Score", color="#E76F51", lw=2)
    plt.axhline(0.5, color="gray", linestyle=":", label="Equilibrium (0.5)")
    plt.xlabel("Epoch", fontsize=11, fontweight="bold")
    plt.ylabel("Probability Score", fontsize=11, fontweight="bold")
    plt.title("Discriminator Prediction Scores", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(str(plot_path))
    plt.close()
    print(f"[INFO] Loss curves plot saved to {plot_path}")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Conditional DCGAN on Animal Faces")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector dimension")
    parser.add_argument("--embed-dim", type=int, default=32, help="Class embedding dimension")
    args = parser.parse_args()

    train_cgan(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        latent_dim=args.latent_dim,
        embed_dim=args.embed_dim
    )
