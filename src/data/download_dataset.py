import os
import sys
import urllib.request
import zipfile
import shutil
from pathlib import Path
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    print(f"Downloading {url} to {output_path}...")
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def main():
    raw_dir = Path("C:/Dev/conditional-gan-animal-faces/data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if already downloaded and extracted
    afhq_dir = raw_dir / "afhq"
    afhq_v2_dir = raw_dir / "afhq_v2"
    if (afhq_dir / "train" / "cat").exists() or (afhq_v2_dir / "train" / "cat").exists():
        print(f"Dataset already exists in {raw_dir}")
        return

    # Dropbox direct download link for AFHQ v1
    # Note: Dropbox links with dl=1 trigger direct zip download
    url = "https://www.dropbox.com/s/vkqwajbhdp9uhox/afhq.zip?dl=1"
    zip_path = raw_dir / "afhq.zip"
    
    try:
        download_url(url, str(zip_path))
        print("Extracting zip file...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        print("Extraction complete!")
        if zip_path.exists():
            zip_path.unlink() # remove archive to save disk space
    except Exception as e:
        print(f"Download failed with error: {e}")
        # Try fallback from HuggingFace snapshot if Dropbox fails
        print("Attempting fallback download via huggingface_hub...")
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="huggan/AFHQ", repo_type="dataset", local_dir=str(raw_dir / "afhq_hf"))
        print("HuggingFace download complete.")

if __name__ == "__main__":
    main()
