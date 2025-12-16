import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class MultiAngleVolumeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root = root_dir
        self.transform = transform
        self.samples = []

        # Collect only numeric folder names
        folders = []
        for f in os.listdir(root_dir):
            try:
                float(f)  # keep only numeric folders
                folders.append(f)
            except:
                continue

        # Sort folders numerically
        for folder in sorted(folders, key=lambda x: float(x)):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                continue

            # Load images
            imgs = sorted([
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])

            if len(imgs) < 4:
                print(f"Warning: {folder} has fewer than 4 images!")
                continue

            # Save 4 images + volume label
            self.samples.append((imgs[:4], float(folder)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_paths, volume = self.samples[idx]
        imgs = []

        for p in img_paths:
            img = Image.open(p).convert("RGB")
            imgs.append(self.transform(img))

        imgs = torch.stack(imgs)  # shape: [4, 3, 224, 224]
        volume = torch.tensor([volume], dtype=torch.float32)
        return imgs, volume
