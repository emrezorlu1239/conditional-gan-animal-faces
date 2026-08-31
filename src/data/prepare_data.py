import io
import os
import json
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms
import torchvision.utils as vutils
import torch

def process_and_save_dataset():
    raw_dir = Path("C:/Dev/conditional-gan-animal-faces/data/raw")
    processed_dir = Path("C:/Dev/conditional-gan-animal-faces/data/processed/afhq_64x64")
    results_dir = Path("C:/Dev/conditional-gan-animal-faces/results/samples")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    class_names = {0: "cat", 1: "dog", 2: "wild"}
    
    for c_name in class_names.values():
        (processed_dir / c_name).mkdir(parents=True, exist_ok=True)
        
    parquet_files = [
        raw_dir / "train-00000-of-00002.parquet",
        raw_dir / "train-00001-of-00002.parquet"
    ]
    
    print("Reading and resizing AFHQ images to 64x64...")
    sample_images = {0: [], 1: [], 2: []}
    counts = {0: 0, 1: 0, 2: 0}
    
    for p_file in parquet_files:
        print(f"Processing {p_file.name}...")
        df = pd.read_parquet(p_file)
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=p_file.name):
            label = row['label']
            img_bytes = row['image']['bytes']
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            img_resized = img.resize((64, 64), Image.Resampling.LANCZOS)
            
            c_name = class_names[label]
            img_filename = f"{c_name}_{counts[label]:05d}.png"
            img_resized.save(processed_dir / c_name / img_filename)
            
            # Collect 6 samples per class for visual verification grid
            if len(sample_images[label]) < 6:
                to_tensor = transforms.ToTensor()
                sample_images[label].append(to_tensor(img_resized))
                
            counts[label] += 1
            
    print("\nExtraction Summary:")
    for label, count in counts.items():
        print(f"Class '{class_names[label]}' (id: {label}): {count} images saved.")
    print(f"Total processed images: {sum(counts.values())}")
    
    # Save a verification grid (3 classes x 6 samples = 18 images)
    all_samples = []
    for label in [0, 1, 2]:
        all_samples.extend(sample_images[label])
    grid_tensor = torch.stack(all_samples)
    grid_path = results_dir / "dataset_sample_grid.png"
    vutils.save_image(grid_tensor, str(grid_path), nrow=6, normalize=False, padding=2)
    print(f"Verification sample grid saved to: {grid_path}")

if __name__ == "__main__":
    process_and_save_dataset()
