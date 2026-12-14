from math import atan2, degrees
import cv2
import numpy as np


def load_garment(path):
    garment = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if garment is None:
        raise FileNotFoundError("Garment image not found")

    if garment.shape[2] == 3:
        alpha = np.full(garment.shape[:2] + (1,), 255, dtype=np.uint8)
        garment = np.concatenate((garment, alpha), axis=2)
    return garment


def overlay_garment(frame, garment, points, width_scale=1.45):
    if points.shape != (4, 2):
        raise ValueError("Need 4 keypoints")
    if garment.shape[2] != 4:
        raise ValueError("Garment needs transparency")

    shoulder_width = np.linalg.norm(points[1] - points[0])
    if shoulder_width <= 1:
        return frame

    garment_height, garment_width = garment.shape[:2]
    new_width = max(2, round(shoulder_width * width_scale))
    new_height = max(2, round(garment_height * new_width / garment_width))
    garment = cv2.resize(garment, (new_width, new_height))

    angle = degrees(atan2(
        points[1][1] - points[0][1],
        points[1][0] - points[0][0],
    ))
    # The model may return the two shoulder points in either order.
    # A reversed order produces an angle close to 180 degrees, which
    # would turn the shirt upside down. Keep the overlay angle near 0.
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    center = np.mean(points[:2], axis=0)
    x = round(center[0] - new_width / 2)
    y = round(center[1] - new_height * 0.12)

    canvas = np.zeros((frame.shape[0], frame.shape[1], 4), dtype=np.uint8)
    sx = max(0, -x)
    sy = max(0, -y)
    dx = max(0, x)
    dy = max(0, y)
    width = min(new_width - sx, frame.shape[1] - dx)
    height = min(new_height - sy, frame.shape[0] - dy)
    if width <= 0 or height <= 0:
        return frame

    canvas[dy:dy + height, dx:dx + width] = garment[sy:sy + height, sx:sx + width]
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, 1)
    rotated = cv2.warpAffine(
        canvas, matrix, (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )

    alpha = rotated[:, :, 3:4].astype(float) / 255
    frame[:] = (
        rotated[:, :, :3] * alpha + frame * (1 - alpha)
    ).astype(np.uint8)
    return frame
