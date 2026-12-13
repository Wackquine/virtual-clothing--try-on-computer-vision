from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import KeypointDataset
from model.model import KeypointModel


data = KeypointDataset("val")
loader = DataLoader(data, batch_size=16)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(Path(__file__).with_name("keypoint_model.pth"),
                                 map_location=device))
model.eval()

total_error = 0
total_points = 0

with torch.no_grad():
    for images, points in loader:
        images = images.to(device)
        points = points.to(device).reshape(-1, 4, 2)
        predictions = model(images).reshape(-1, 4, 2)
        errors = torch.linalg.vector_norm(predictions - points, dim=2)
        total_error += errors.sum().item()
        total_points += errors.numel()

print("Average keypoint error:", round(total_error / total_points, 4))
