"""Render a transparent 2D garment over detected body keypoints."""

from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np


def load_garment(path: str | Path) -> np.ndarray:
    """Load a garment PNG, preserving its alpha channel."""
    garment = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if garment is None:
        raise FileNotFoundError(f"Garment image not found: {path}")
    if garment.shape[2] == 3:
        alpha = np.full(garment.shape[:2] + (1,), 255, dtype=np.uint8)
        garment = np.concatenate((garment, alpha), axis=2)
    return garment


def overlay_garment(
    frame: np.ndarray,
    garment: np.ndarray,
    keypoints: np.ndarray,
    width_scale: float = 1.45,
) -> np.ndarray:
    """Overlay a garment using shoulder points as its position and scale.

    ``keypoints`` must contain left shoulder, right shoulder, left hip,
    right hip in pixel coordinates. The garment PNG should have transparency.
    """
    if keypoints.shape != (4, 2):
        raise ValueError("Expected keypoints with shape (4, 2)")
    if garment.ndim != 3 or garment.shape[2] != 4:
        raise ValueError("Garment must be a BGRA image with transparency")

    left_shoulder, right_shoulder = keypoints[:2]
    shoulder_width = float(np.linalg.norm(right_shoulder - left_shoulder))
    if shoulder_width <= 1:
        return frame

    garment_height, garment_width = garment.shape[:2]
    target_width = max(2, round(shoulder_width * width_scale))
    target_height = max(2, round(garment_height * target_width / garment_width))
    resized = cv2.resize(garment, (target_width, target_height))

    angle = degrees(atan2(
        float(right_shoulder[1] - left_shoulder[1]),
        float(right_shoulder[0] - left_shoulder[0]),
    ))
    anchor_x, anchor_y = np.mean(keypoints[:2], axis=0)
    canvas = np.zeros(
        (frame.shape[0], frame.shape[1], 4), dtype=np.uint8
    )
    top_left_x = round(anchor_x - target_width / 2)
    top_left_y = round(anchor_y - target_height * 0.12)
    source_x1 = max(0, -top_left_x)
    source_y1 = max(0, -top_left_y)
    destination_x1 = max(0, top_left_x)
    destination_y1 = max(0, top_left_y)
    copy_width = min(target_width - source_x1, frame.shape[1] - destination_x1)
    copy_height = min(target_height - source_y1, frame.shape[0] - destination_y1)
    if copy_width <= 0 or copy_height <= 0:
        return frame
    canvas[
        destination_y1:destination_y1 + copy_height,
        destination_x1:destination_x1 + copy_width,
    ] = resized[source_y1:source_y1 + copy_height, source_x1:source_x1 + copy_width]

    center = (float(anchor_x), float(anchor_y))
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rotation,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha = rotated[:, :, 3:4].astype(np.float32) / 255.0
    foreground = rotated[:, :, :3].astype(np.float32)
    background = frame.astype(np.float32)
    frame[:] = (foreground * alpha + background * (1.0 - alpha)).astype(np.uint8)
    return frame
