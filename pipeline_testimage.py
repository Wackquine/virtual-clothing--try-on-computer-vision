import json
from pathlib import Path

import cv2
import torch

from core.renderer import load_garment, overlay_garment
from core.body_proportions import calculate_body_proportions
from core.fit_classifier import classify_fit
from model.model import KeypointModel, normalize_image

project = Path(__file__).parent
image_file = project / "data" / "processed" / "images_testing" / "camera" / "val" / "testing_show_val.jpg"
model_file = project / "model" / "keypoint_model.pth"
shirt_file = project / "assets" / "shirt.png"
sizes_file = project / "assets" / "shirt_sizes.json"
shirt_size = "medium"


def show(title, image):
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyWindow(title)

image = cv2.imread(str(image_file))
if image is None:
    raise FileNotFoundError(image_file)
show("1. Cropped validation image", image)

height, width = image.shape[:2]
small = cv2.resize(image, (224, 224))
show("2. Resized model input", small)

rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
tensor = torch.tensor(rgb).permute(2, 0, 1).float() / 255
tensor = normalize_image(tensor).unsqueeze(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()

with torch.no_grad():
    points = model(tensor.to(device))[0].cpu().numpy().reshape(4, 2)

prediction = small.copy()
for x, y in (points * 224).astype(int):
    cv2.circle(prediction, (x, y), 6, (0, 255, 0), -1)
show("3. Model prediction", prediction)

points[:, 0] *= width
points[:, 1] *= height
keypoints = image.copy()
for x, y in points.astype(int):
    cv2.circle(keypoints, (x, y), 6, (0, 255, 0), -1)
show("4. Full-size keypoints", keypoints)
body = calculate_body_proportions(points.tolist())
body["shoulder_ratio"] = body["shoulder_width"] / width
with sizes_file.open() as file:
    sizes = json.load(file)
fit = classify_fit(body, sizes[shirt_size])

result = overlay_garment(
    image.copy(), load_garment(shirt_file), points, width_scale=1.8
)

for x, y in points.astype(int):
    cv2.circle(result, (x, y), 6, (0, 255, 0), -1)

text = [
    "Size: " + shirt_size,
    "Shoulder: %.1f" % body["shoulder_width"],
    "Hip: %.1f" % body["hip_width"],
    "Torso: %.1f" % body["torso_length"],
    "Fit: " + fit["recommendation"],
]
for i, line in enumerate(text):
    cv2.putText(result, line, (10, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)

cv2.imshow("Direct validation prediction", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
