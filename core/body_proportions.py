from math import hypot


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def calculate_body_proportions(points):
    if len(points) != 4:
        raise ValueError("Need 4 points")

    left_shoulder, right_shoulder, left_hip, right_hip = points
    shoulder_center = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2,
    )
    hip_center = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2,
    )

    shoulder_width = distance(left_shoulder, right_shoulder)
    if shoulder_width == 0:
        raise ValueError("Shoulder points are the same")

    hip_width = distance(left_hip, right_hip)
    torso_length = distance(shoulder_center, hip_center)

    return {
        "shoulder_width": shoulder_width,
        "hip_width": hip_width,
        "torso_length": torso_length,
        "torso_ratio": torso_length / shoulder_width,
        "hip_ratio": hip_width / shoulder_width,
    }
