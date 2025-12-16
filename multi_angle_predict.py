import torch
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn
import glob
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
base = models.resnet18(pretrained=False)
base.fc = nn.Identity()
regressor = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
)

checkpoint = torch.load("bucket_volume_model.pth", map_location=device)
base.load_state_dict(checkpoint["encoder"])
regressor.load_state_dict(checkpoint["regressor"])

base = base.to(device)
regressor = regressor.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict(folder):
    images = sorted(glob.glob(folder + "/*.jpg"))[:4]
    imgs = [transform(Image.open(p).convert("RGB")) for p in images]
    imgs = torch.stack(imgs).to(device)

    # Extract features
    feats = []
    for i in range(4):
        f = base(imgs[i].unsqueeze(0))
        feats.append(f)

    feat = torch.stack(feats).mean(0)
    pred = regressor(feat).item()

    if pred < 5:
        return f"{pred*1000:.0f} ml ({pred:.2f} L)"
    return f"{pred:.2f} L"

# Example usage:
# print(predict("dataset/3.0"))
