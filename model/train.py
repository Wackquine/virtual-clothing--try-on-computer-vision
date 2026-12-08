"""Train the keypoint model on the prepared training images."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.dataset import KeypointDataset
from model.model import KeypointModel


def main() -> None:
    dataset = KeypointDataset("train")
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    model = KeypointModel().to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    epochs = 30

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, keypoints in loader:
            images = images.to(device)
            keypoints = keypoints.to(device)

            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_function(predictions, keypoints)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)

        average_loss = total_loss / len(dataset)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")

    model_path = Path(__file__).with_name("keypoint_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
