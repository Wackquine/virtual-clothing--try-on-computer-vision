import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from core.body_proportions import calculate_body_proportions
from core.fit_classifier import classify_fit
from model.model import KeypointModel, normalize_image
from core.renderer import load_garment, overlay_garment


project = Path(__file__).parent
model_file = project / "model" / "keypoint_model.pth"
garment_file = project / "assets" / "shirt.png"
sizes_file = project / "assets" / "shirt_sizes.json"
shirt_size = "medium"
#default_image = project / "data/processed/images_testing/camera/val/testing_showMedium.jpg" 
default_image = project / "data/processed/images_testing/camera/val/testing_showLarge.jpg" 

output_file = project / "pipeline_output.jpg"
names = ["Left shoulder", "Right shoulder", "Left hip", "Right hip"]
face_cascade_file = project / "data" / "haarcascade_frontalface_default.xml"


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


image_file = Path(sys.argv[1]) if len(sys.argv) > 1 else default_image
image = cv2.imread(str(image_file))
if image is None:
    raise FileNotFoundError("Input image not found")
if not model_file.exists():
    raise FileNotFoundError("Trained model not found")
if not garment_file.exists():
    raise FileNotFoundError("Shirt PNG not found")

face_detector = cv2.CascadeClassifier(str(face_cascade_file))
if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded")

#1
show("1. Input image", image)

#2: Preprocess only the image used for face detection.
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray = clahe.apply(gray)
show("2. Grayscale + CLAHE", gray)

faces = face_detector.detectMultiScale(gray, 1.3, 5)
if len(faces) == 0:
    raise ValueError("No face detected; cannot create the body crop")

#3: Use the largest face to create the body crop.
x, y, face_width, face_height = max(faces, key=lambda box: box[2] * box[3])
height, width = image.shape[:2]
chin_y = y + face_height
available_below_face = height - chin_y
crop_size = min(max(face_width * 4, face_height * 4),
                min(width, available_below_face))
if crop_size <= 0:
    raise ValueError("Not enough image below the detected face for a body crop")
center_x = x + face_width // 2
crop_left = max(0, min(center_x - crop_size // 2, width - crop_size))
crop_top = chin_y
body_crop = image[crop_top:crop_top + crop_size,
                  crop_left:crop_left + crop_size].copy()
face_and_crop = image.copy()
cv2.rectangle(face_and_crop, (x, y), (x + face_width, y + face_height),
              (0, 255, 255), 2)
cv2.rectangle(face_and_crop, (crop_left, crop_top),
              (crop_left + crop_size, crop_top + crop_size),
              (0, 255, 0), 2)
show("3. Face and body crop boxes", face_and_crop)
show("4. Face-guided body crop", body_crop)

#4: This is the exact resized body crop passed to the model.
small = cv2.resize(body_crop, (224, 224), interpolation=cv2.INTER_AREA)
show("5. Resized body crop", small)

#5: Prepare the resized crop for inference.
rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
base_tensor = torch.tensor(rgb).permute(2, 0, 1).float() / 255
image_tensor = normalize_image(base_tensor)
model_input = image_tensor.unsqueeze(0)

#6: Run the model and show its prediction on the resized crop.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()
with torch.no_grad():
    normalized_points = model(model_input.to(device))[0].cpu().numpy().reshape(4, 2)
show("6. Model prediction", draw_points(small, normalized_points * 224))

#7
points = normalized_points * crop_size
points[:, 0] += crop_left
points[:, 1] += crop_top
show("7. Pixel keypoints", draw_points(image, points))

#8
if points.shape != (4, 2):
    raise ValueError("Model did not return 4 keypoints")
if np.linalg.norm(points[1] - points[0]) == 0:
    raise ValueError("Shoulder points are the same")
show("8. Validated keypoints", draw_points(image, points))

measurements = calculate_body_proportions(points.tolist())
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
show("9. Measurements", result)

#9: Overlay the shirt PNG using the predicted shoulder points.
garment = load_garment(garment_file)
final_output = overlay_garment(image.copy(), garment, points, width_scale=2.2)
final_output = draw_fit_status(final_output, shirt_size, fit)

show("10. Final output with shirt overlay", final_output)
cv2.imwrite(str(output_file), final_output)
cv2.destroyAllWindows()
print("Saved to", output_file)
