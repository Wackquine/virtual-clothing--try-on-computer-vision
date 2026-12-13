import json
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from model.model import normalize_image


class KeypointDataset(Dataset):
    def __init__(self, split):
        if split not in ["train", "val"]:
            raise ValueError("Split must be train or val")

        self.split = split
        self.folder = Path(__file__).parent / "processed"
        file = self.folder / (split + ".json")

        if not file.exists():
            raise FileNotFoundError("Dataset file not found")

        with file.open() as f:
            self.samples = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = self.folder / sample["image"]
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError("Image not found")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.tensor(image).permute(2, 0, 1).float() / 255

        points = torch.tensor(sample["keypoints"], dtype=torch.float32)
        points = points.reshape(4, 2)

        if self.split == "train" and random.random() < 0.5:
            image = torch.flip(image, [2])
            points[:, 0] = 1 - points[:, 0]

        image = normalize_image(image)
        return image, points.reshape(8)


if __name__ == "__main__":
    data = KeypointDataset("train")
    image, points = data[0]
    print("Samples:", len(data))
    print("Image shape:", image.shape)
    print("Points shape:", points.shape)
