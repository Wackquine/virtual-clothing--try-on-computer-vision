import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from core.body_proportions import calculate_body_proportions
from model.model import KeypointModel, normalize_image


project = Path(__file__).parent
model_file = project / "model" / "keypoint_model.pth"
default_image = project / "data/processed/images/camera/val/val_00000.jpg"
output_file = project / "pipeline_output.jpg"
names = ["Left shoulder", "Right shoulder", "Left hip", "Right hip"]


def show(title, image):
    cv2.imshow(title, image)
    print(title, "- press any key")
    cv2.waitKey(0)
    cv2.destroyWindow(title)


def draw_points(image, points):
    image = image.copy()
    for point, name in zip(points, names):
        x, y = point.astype(int)
        cv2.circle(image, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(image, name, (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return image


def draw_result(image, points, measurements):
    image = draw_points(image, points)
    shoulders = points[:2].astype(int)
    hips = points[2:].astype(int)
    shoulder_middle = np.mean(shoulders, axis=0).astype(int)
    hip_middle = np.mean(hips, axis=0).astype(int)

    cv2.line(image, tuple(shoulders[0]), tuple(shoulders[1]), (0, 255, 255), 2)
    cv2.line(image, tuple(hips[0]), tuple(hips[1]), (0, 255, 255), 2)
    cv2.line(image, tuple(shoulder_middle), tuple(hip_middle), (255, 0, 255), 2)

    text = [
        "Shoulder width: %.1f" % measurements["shoulder_width"],
        "Hip width: %.1f" % measurements["hip_width"],
        "Torso length: %.1f" % measurements["torso_length"],
        "Torso ratio: %.2f" % measurements["torso_ratio"],
        "Hip ratio: %.2f" % measurements["hip_ratio"],
    ]
    for i, line in enumerate(text):
        cv2.putText(image, line, (20, 30 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return image


image_file = Path(sys.argv[1]) if len(sys.argv) > 1 else default_image
image = cv2.imread(str(image_file))
if image is None:
    raise FileNotFoundError("Input image not found")
if not model_file.exists():
    raise FileNotFoundError("Trained model not found")

show("1. Input image", image)

crop = image
show("2. Already cropped image", crop)

small = cv2.resize(crop, (256, 256))
rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
image_tensor = torch.tensor(rgb).permute(2, 0, 1).float() / 255
image_tensor = normalize_image(image_tensor).unsqueeze(0)
show("3. Preprocessed image", small)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()

with torch.no_grad():
    normalized_points = model(image_tensor.to(device))[0].cpu().numpy().reshape(4, 2)

show("4. Model keypoints", draw_points(small, normalized_points * 256))

height, width = crop.shape[:2]
points = normalized_points * [width, height]
show("5. Pixel keypoints", draw_points(crop, points))

if points.shape != (4, 2):
    raise ValueError("Model did not return 4 keypoints")
if np.linalg.norm(points[1] - points[0]) == 0:
    raise ValueError("Shoulder points are the same")
show("6. Validated keypoints", draw_points(crop, points))

measurements = calculate_body_proportions(points.tolist())
print("Measurements:")
for name, value in measurements.items():
    print(name, round(value, 4))

result = draw_result(crop, points, measurements)
show("7. Measurements", result)
cv2.imwrite(str(output_file), result)
show("8. Final output", result)
cv2.destroyAllWindows()
print("Saved to", output_file)
