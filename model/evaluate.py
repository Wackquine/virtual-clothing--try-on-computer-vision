"""Measure average keypoint error on the validation data."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import KeypointDataset
from model.model import KeypointModel


def main() -> None:
    dataset = KeypointDataset("val")
    loader = DataLoader(dataset, batch_size=16)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeypointModel().to(device)
    model_path = Path(__file__).with_name("keypoint_model.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    total_error = 0.0
    total_points = 0

    with torch.no_grad():
        for images, keypoints in loader:
            images = images.to(device)
            keypoints = keypoints.to(device)

            predictions = model(images).reshape(-1, 4, 2)
            targets = keypoints.reshape(-1, 4, 2)
            errors = torch.linalg.vector_norm(predictions - targets, dim=2)

            total_error += errors.sum().item()
            total_points += errors.numel()

    average_error = total_error / total_points
    print(f"Average keypoint error: {average_error:.4f} (normalized coordinates)")


if __name__ == "__main__":
    main()