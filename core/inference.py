import json
import cv2
import torch
from pathlib import Path

from core.body_proportions import calculate_body_proportions
from core.fit_classifier import classify_fit
from core.hud import draw_fit_hud
from core.renderer import load_garment, overlay_garment
from model.model import KeypointModel, normalize_image


project = Path(__file__).resolve().parents[1]
model_file = project / "model" / "keypoint_model.pth"
shirt_file = project / "assets" / "shirt.png"
sizes_file = project / "assets" / "shirt_sizes.json"

shirt_size = input("Choose shirt size (small, medium, large): ").lower()
with sizes_file.open() as file:
    sizes = json.load(file)
if shirt_size not in sizes:
    raise ValueError("Choose small, medium, or large")
shirt = sizes[shirt_size]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()
garment = load_garment(shirt_file)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open camera")

try:
    while True:
        success, camera_frame = camera.read()
        if not success:
            break

        height, width = camera_frame.shape[:2]
        crop_size = min(height, width)
        left = (width - crop_size) // 2
        top = (height - crop_size) // 2
        frame = camera_frame[top:top + crop_size, left:left + crop_size].copy()

        image = cv2.resize(frame, (256, 256))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.tensor(image).permute(2, 0, 1).float() / 255
        image = normalize_image(image).unsqueeze(0).to(device)

        with torch.no_grad():
            points = model(image)[0].cpu().numpy().reshape(4, 2)

        points[:, 0] *= crop_size
        points[:, 1] *= crop_size

        body = calculate_body_proportions(points.tolist())
        body["shoulder_ratio"] = body["shoulder_width"] / crop_size
        fit = classify_fit(body, shirt)

        if body["shoulder_width"] < crop_size * 0.15:
            cv2.putText(frame, "Weak prediction - retrain model", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            frame = overlay_garment(frame, garment, points)
        for x, y in points.astype(int):
            cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(frame, "Size: " + shirt_size, (20, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        frame = draw_fit_hud(frame, fit)

        cv2.imshow("Body Fit Demo - Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
