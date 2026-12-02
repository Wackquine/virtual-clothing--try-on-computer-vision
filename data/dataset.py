import json
import random
from pathlib import Path
from typing import TypedDict

import cv2
import torch
from torch.utils.data import Dataset

from model.model import normalize_image


class Sample(TypedDict):
    image: str
    keypoints: list[float]


class KeypointDataset(Dataset):
    """Loads prepared person crops and their normalized keypoint labels."""

    def __init__(self, split: str) -> None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")

        self.split = split
        self.data_dir = Path(__file__).resolve().parent / "processed"
        manifest_path = self.data_dir / f"{split}.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

        with manifest_path.open(encoding="utf-8") as file:
            self.samples: list[Sample] = json.load(file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image_path = self.data_dir / sample["image"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        keypoints = torch.tensor(
            sample["keypoints"], dtype=torch.float32
        ).reshape(4, 2)

        if keypoints.numel() != 8:
            raise ValueError(f"Expected 8 keypoint values in {image_path}")

        if self.split == "train" and random.random() < 0.5:
            image_tensor = torch.flip(image_tensor, dims=(2,))
            keypoints[:, 0] = 1.0 - keypoints[:, 0]

        return normalize_image(image_tensor), keypoints.reshape(8)


if __name__ == "__main__":
    train_dataset = KeypointDataset("train")
    image, keypoints = train_dataset[0]
    print("Training samples:", len(train_dataset))
    print("Image tensor shape:", tuple(image.shape))
    print("Keypoint tensor shape:", tuple(keypoints.shape))
