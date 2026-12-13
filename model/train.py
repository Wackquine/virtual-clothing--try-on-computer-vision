from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.dataset import KeypointDataset
from model.model import KeypointModel


data = KeypointDataset("train")
loader = DataLoader(data, batch_size=16, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

for epoch in range(30):
    total_loss = 0

    for images, points in loader:
        images = images.to(device)
        points = points.to(device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_function(predictions, points)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    print("Epoch", epoch + 1, "Loss", total_loss / len(data))

torch.save(model.state_dict(), Path(__file__).with_name("keypoint_model.pth"))
print("Model saved")
