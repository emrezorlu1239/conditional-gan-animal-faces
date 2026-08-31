"""
Interactive Web Application for Conditional Animal Face Generation using Gradio.

Features:
    - Animal Class Selection: Cat, Dog, Wildlife
    - Batch / Diversity Generation: 1 to 9 images per click
    - Random or Custom Seed Control for reproducibility
    - Fast GPU Inference (<10ms per batch)
"""

import sys
import io
from pathlib import Path
from typing import List
from PIL import Image

import torch
import gradio as gr

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.generator import ConditionalGenerator
from src.data.dataset import CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE

# Load Model Checkpoint
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = PROJECT_ROOT / "models/checkpoints/cgan_epoch_035.pt"

print(f"[INFO] Loading cDCGAN model from {CHECKPOINT_PATH} on {DEVICE}...")
checkpoint = torch.load(str(CHECKPOINT_PATH), map_location=DEVICE)
config = checkpoint.get("config", {"num_classes": 3, "latent_dim": 100, "embed_dim": 32})

generator = ConditionalGenerator(
    num_classes=config["num_classes"],
    latent_dim=config["latent_dim"],
    embed_dim=config["embed_dim"],
    ngf=64,
    channels=3
).to(DEVICE)

generator.load_state_dict(checkpoint["netG_state_dict"])
generator.eval()
print("[INFO] Model loaded successfully!")

CLASS_MAP = {"Cat": 0, "Dog": 1, "Wildlife": 2}


def generate_animal_faces(
    animal_class: str,
    num_images: int = 4,
    seed: int = -1
) -> List[Image.Image]:
    """
    Synthesizes synthetic animal faces based on selected class.
    """
    if seed >= 0:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    class_id = CLASS_MAP.get(animal_class, 0)
    latent_dim = config["latent_dim"]

    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, device=DEVICE)
        labels = torch.full((num_images,), class_id, dtype=torch.long, device=DEVICE)
        fake_tensors = generator(noise, labels).cpu()

        # Denormalize from [-1, 1] to [0, 1]
        fake_tensors = (fake_tensors + 1.0) / 2.0
        fake_tensors = torch.clamp(fake_tensors, 0.0, 1.0)

    pil_images = []
    for i in range(num_images):
        img_tensor = fake_tensors[i]
        # (3, H, W) -> (H, W, 3)
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
        # Upscale with bicubic interpolation for pleasant gallery view
        pil_img = Image.fromarray(img_np).resize((256, 256), Image.Resampling.BICUBIC)
        pil_images.append(pil_img)

    return pil_images


with gr.Blocks(title="Conditional Animal Face Generator") as demo:
    gr.Markdown(
        """
        # 🐾 Class-Conditional Animal Face Generator
        ### Synthesize realistic synthetic animal faces using a Conditional DCGAN trained on the **AFHQ** dataset.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Generation Controls")
            class_dropdown = gr.Dropdown(
                choices=["Cat", "Dog", "Wildlife"],
                value="Cat",
                label="Select Animal Category",
                info="Target animal class condition for the generator."
            )
            count_slider = gr.Slider(
                minimum=1,
                maximum=9,
                value=4,
                step=1,
                label="Number of Images",
                info="Generates diverse variations for the selected class."
            )
            seed_input = gr.Number(
                value=-1,
                label="Random Seed (-1 for Random)",
                precision=0,
                info="Set a fixed seed for reproducible image generation."
            )
            generate_btn = gr.Button("🎨 Generate Animal Faces", variant="primary", size="lg")

        with gr.Column(scale=2):
            gr.Markdown("### 🖼️ Generated Synthetic Animal Faces")
            output_gallery = gr.Gallery(
                label="Generated Output Gallery",
                show_label=False,
                columns=2,
                rows=2,
                height="auto",
                object_fit="contain"
            )

    # Wire event handler
    generate_btn.click(
        fn=generate_animal_faces,
        inputs=[class_dropdown, count_slider, seed_input],
        outputs=output_gallery
    )

    gr.Markdown(
        """
        ---
        **Model Architecture:** Conditional DCGAN (Radford et al., 2015 / Mirza & Osindero, 2014)  
        **Training Data:** AFHQ Dataset (16,130 images) | **Hardware:** NVIDIA GeForce RTX 5060  
        """
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="teal", neutral_hue="slate"))
