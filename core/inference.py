import json
from pathlib import Path

import cv2
import torch

from core.body_proportions import calculate_body_proportions
from core.fit_classifier import classify_fit
from core.hud import draw_fit_hud
from core.renderer import load_garment, overlay_garment
from model.model import KeypointModel, normalize_image

project = Path(__file__).resolve().parents[1]
model_file = project / "model" / "keypoint_model.pth"
shirt_file = project / "assets" / "shirt.png"
sizes_file = project / "assets" / "shirt_sizes.json"
face_file = project / "data" / "haarcascade_frontalface_default.xml"

shirt_size = input("Choose shirt size (small, medium, large): ").lower()
with sizes_file.open() as file:
    sizes = json.load(file)
if shirt_size not in sizes:
    raise ValueError("Choose small, medium, or large")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointModel().to(device)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()
shirt = load_garment(shirt_file)
faces = cv2.CascadeClassifier(str(face_file))


def get_body_crop(frame, found_faces):
    x, y, w, h = max(found_faces, key=lambda face: face[2] * face[3])
    top = y + h
    size = min(w * 4, h * 4, frame.shape[1], frame.shape[0] - top)
    if size <= 0:
        return None
    left = x + w // 2 - size // 2
    left = max(0, min(left, frame.shape[1] - size))
    return frame[top:top + size, left:left + size], left, top, size


camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open camera")

try:
    show_garment = True
    while True:
        ok, frame = camera.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        found_faces = faces.detectMultiScale(gray, 1.3, 5)

        # A face is required to create a valid dataset-style crop.
        if len(found_faces) == 0:
            display_frame = frame.copy()
            cv2.putText(display_frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(display_frame, "Show your face and full upper body",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 0, 255), 2)
            cv2.imshow("Body Fit Demo - Press Q to quit", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("g"):
                show_garment = not show_garment
            continue

        crop = get_body_crop(frame, found_faces)
        if crop is None:
            continue
        body_crop, left, top, size = crop

        image = cv2.resize(body_crop, (224, 224))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.tensor(image).permute(2, 0, 1).float() / 255
        image = normalize_image(image).unsqueeze(0).to(device)

        with torch.no_grad():
            points = model(image)[0].cpu().numpy().reshape(4, 2) * size

        body = calculate_body_proportions(points.tolist())
        body["shoulder_ratio"] = body["shoulder_width"] / size
        fit = classify_fit(body, sizes[shirt_size])
        points[:, 0] += left
        points[:, 1] += top

        if body["shoulder_width"] < size * .15:
            cv2.putText(frame, "Weak prediction", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
        elif show_garment:
            frame = overlay_garment(frame, shirt, points)

        for x, y in points.astype(int):
            cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(frame, "Size: " + shirt_size, (20, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        cv2.putText(frame, "Garment: " + ("ON" if show_garment else "OFF") + " (G)",
                    (20, 195), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    (255, 255, 255), 2)
        frame = draw_fit_hud(frame, fit)
        cv2.imshow("Body Fit Demo - Press Q to quit", frame)

        key = cv2.waitKey(1) & 255
        if key == ord("q"):
            break
        if key == ord("g"):
            show_garment = not show_garment
finally:
    camera.release()
    cv2.destroyAllWindows()
