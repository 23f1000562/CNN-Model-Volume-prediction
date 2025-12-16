import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from multi_angle_dataset import MultiAngleVolumeDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Transform settings
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load dataset
dataset = MultiAngleVolumeDataset("dataset", transform)
train_loader = DataLoader(dataset, batch_size=1, shuffle=True)

# Base model (encoder)
base = models.resnet18(pretrained=True)
base.fc = nn.Identity()
base = base.to(device)

# Regression head
regressor = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
).to(device)

optimizer = torch.optim.Adam(list(base.parameters()) + list(regressor.parameters()), lr=1e-4)


# ==========================
#   WEIGHTED LOSS FUNCTION
# ==========================
def volume_weight(v):
    v = float(v)
    
    if v < 0.5:      # 0.25 L → focus very strongly
        return 12.0
    if v < 1.0:      # 0.5 L, 0.75 L
        return 6.0
    if v < 5.0:      # 1–5 L range
        return 2.0
    return 1.0       # Above 5 L is easy → low weight


epochs = 50   # more epochs helps learning small volumes

for epoch in range(epochs):
    total_loss = 0
    for imgs, vols in train_loader:
        imgs = imgs.to(device)
        vols = vols.to(device)

        # Extract features from 4 angles
        imgs = imgs.squeeze(0)
        features = []

        for i in range(4):
            f = base(imgs[i].unsqueeze(0))
            features.append(f)

        features = torch.stack(features).mean(0)

        # Regression
        out = regressor(features)

        # Weighted loss
        mse = (out - vols)**2
        w = volume_weight(vols.item())
        loss = mse.mean() * w

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss/len(train_loader):.4f}")

# Save final model
torch.save({
    "encoder": base.state_dict(),
    "regressor": regressor.state_dict()
}, "bucket_volume_model.pth")

print("Model saved as bucket_volume_model.pth")
