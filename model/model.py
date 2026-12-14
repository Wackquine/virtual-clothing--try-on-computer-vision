import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class KeypointModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer("anchors", torch.tensor([
            0.75, 0.17,
            0.25, 0.17,
            0.70, 0.85,
            0.35, 0.85,
        ]))

        self.features = mobilenet_v2(
            weights=MobileNet_V2_Weights.DEFAULT
        ).features

        self.regression_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(1280 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 8),
            nn.Sigmoid(),
        )

    def forward(self, image):
        values = self.regression_head(self.features(image))
        return self.anchors + 0.15 * (values - 0.5)


def normalize_image(image):
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (image - mean) / std
