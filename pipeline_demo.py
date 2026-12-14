import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import ColorJitter

from core.body_proportions import calculate_body_proportions
from core.fit_classifier import classify_fit
from model.model import KeypointModel, normalize_image
from core.renderer import load_garment, overlay_garment


project = Path(__file__).parent
model_file = project / "model" / "keypoint_model.pth"
garment_file = project / "assets" / "shirt.png"
sizes_file = project / "assets" / "shirt_sizes.json"
shirt_size = "medium"
default_image = project / "data/processed/images_testing/camera/val/testing_show.jpg" 
#default_image = project / "data/processed/images/camera/val/testing_show.jpg"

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


def draw_result(image, points, measurements, fit):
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
        "Shoulder: " + fit["shoulder"],
        "Torso: " + fit["torso"],
        "Hip: " + fit["hip"],
        "Result: " + fit["recommendation"],
    ]
    for i, line in enumerate(text):
        cv2.putText(image, line, (20, 30 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return image


def draw_fit_status(image, shirt_size, fit):
    """Show only the shirt overlay and a simple fit status."""
    image = image.copy()
    cv2.putText(image, "Shirt size: " + shirt_size, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(image, "Fit: " + fit["recommendation"], (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return image


def tensor_to_image(image_tensor):
    image = image_tensor.detach().clamp(0, 1).permute(1, 2, 0).numpy()
    return cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def denormalize_image(image_tensor):
    mean = image_tensor.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = image_tensor.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return image_tensor * std + mean


image_file = Path(sys.argv[1]) if len(sys.argv) > 1 else default_image
image = cv2.imread(str(image_file))
if image is None:
    raise FileNotFoundError("Input image not found")
if not model_file.exists():
    raise FileNotFoundError("Trained model not found")
if not garment_file.exists():
    raise FileNotFoundError("Shirt PNG not found")

#1
show("1. Input image", image)


#3
small = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
show("2. Resized image", small)

#4: Augmentation is used during training, not during inference.
rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
base_tensor = torch.tensor(rgb).permute(2, 0, 1).float() / 255
color_augmentation = ColorJitter(
    brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03
)
augmented_tensor = color_augmentation(base_tensor)
show("3. Training augmentation preview", tensor_to_image(augmented_tensor))

#5: Apply the same normalization used in data/dataset.py.
image_tensor = normalize_image(base_tensor)
model_input = image_tensor.unsqueeze(0)
print("Model input shape:", tuple(model_input.shape))
print("Normalized range: %.3f to %.3f" %
      (image_tensor.min().item(), image_tensor.max().item()))
show("4. Normalized image preview", tensor_to_image(denormalize_image(image_tensor)))

#6
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()
with torch.no_grad():
    normalized_points = model(model_input.to(device))[0].cpu().numpy().reshape(4, 2)
show("5. Model keypoints", draw_points(small, normalized_points * 224))

#7
height, width = image.shape[:2]
points = normalized_points * [width, height]
show("6. Pixel keypoints", draw_points(image, points))

#8
if points.shape != (4, 2):
    raise ValueError("Model did not return 4 keypoints")
if np.linalg.norm(points[1] - points[0]) == 0:
    raise ValueError("Shoulder points are the same")
show("7. Validated keypoints", draw_points(image, points))

measurements = calculate_body_proportions(points.tolist())
crop_size = min(image.shape[:2])
measurements["shoulder_ratio"] = measurements["shoulder_width"] / crop_size

with sizes_file.open() as file:
    sizes = json.load(file)
fit = classify_fit(measurements, sizes[shirt_size])

print("Measurements:")
for name, value in measurements.items():
    print(name, round(value, 4))

print("\nCalculation details:")
print("Shoulder width = distance(left shoulder, right shoulder) = %.2f pixels" %
      measurements["shoulder_width"])
print("Hip width = distance(left hip, right hip) = %.2f pixels" %
      measurements["hip_width"])
print("Torso length = distance(shoulder center, hip center) = %.2f pixels" %
      measurements["torso_length"])
print("Torso ratio = torso length / shoulder width = %.2f / %.2f = %.4f" %
      (measurements["torso_length"], measurements["shoulder_width"],
       measurements["torso_ratio"]))
print("Hip ratio = hip width / shoulder width = %.2f / %.2f = %.4f" %
      (measurements["hip_width"], measurements["shoulder_width"],
       measurements["hip_ratio"]))
print("\nShirt size:", shirt_size)
print("Shoulder fit:", fit["shoulder"])
print("Torso fit:", fit["torso"])
print("Hip fit:", fit["hip"])
print("Overall result:", fit["recommendation"])

result = draw_result(image, points, measurements, fit)
show("8. Measurements", result)

#9: Overlay the shirt PNG using the predicted shoulder points.
garment = load_garment(garment_file)
final_output = overlay_garment(image.copy(), garment, points)
final_output = draw_fit_status(final_output, shirt_size, fit)

show("9. Final output with shirt overlay", final_output)
cv2.imwrite(str(output_file), final_output)
cv2.destroyAllWindows()
print("Saved to", output_file)
