import torch
import torch.nn as nn
from torchvision import models

checkpoint = torch.load("bucket_volume_model.pth", map_location="cpu")

class VolumeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()

        self.regressor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        self.encoder.load_state_dict(checkpoint["encoder"])
        self.regressor.load_state_dict(checkpoint["regressor"])

    def forward(self, x):
        # x shape: (4, 3, 224, 224)
        feats = []
        for i in range(4):
            feats.append(self.encoder(x[i].unsqueeze(0)))

        feats = torch.stack(feats).mean(0)
        out = self.regressor(feats)
        return out

model = VolumeModel()
model.eval()

dummy = torch.randn(4, 3, 224, 224)

torch.onnx.export(
    model,
    dummy,
    "bucket_volume_model.onnx",
    input_names=["images"],
    output_names=["volume"],
    opset_version=17,
)
