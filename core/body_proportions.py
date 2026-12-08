"""Compute body proportions from four detected keypoints."""

from math import hypot
from typing import Sequence


Point = Sequence[float]


def _distance(first: Point, second: Point) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def calculate_body_proportions(
    keypoints: Sequence[Point],
) -> dict[str, float]:
    """Return body measurements from left/right shoulders and hips.

    Keypoint order: left shoulder, right shoulder, left hip, right hip.
    Coordinates may be normalized or pixel coordinates; ratios are unchanged.
    """
    if len(keypoints) != 4 or any(len(point) != 2 for point in keypoints):
        raise ValueError("Expected four keypoints in (x, y) format")

    left_shoulder, right_shoulder, left_hip, right_hip = keypoints
    shoulder_midpoint = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2,
    )
    hip_midpoint = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2,
    )

    shoulder_width = _distance(left_shoulder, right_shoulder)
    if shoulder_width == 0:
        raise ValueError("Shoulder points cannot be identical")

    hip_width = _distance(left_hip, right_hip)
    torso_length = _distance(shoulder_midpoint, hip_midpoint)
    return {
        "shoulder_width": shoulder_width,
        "hip_width": hip_width,
        "torso_length": torso_length,
        "torso_ratio": torso_length / shoulder_width,
        "hip_ratio": hip_width / shoulder_width,
    }
