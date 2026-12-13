from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from core.renderer import load_garment, overlay_garment
from model.model import KeypointModel, normalize_image


def main():
    project = Path(__file__).resolve().parents[1]
    model_file = project / "model" / "keypoint_model.pth"
    garment = load_garment(project / "assets" / "shirt.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeypointModel().to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera")

    names = ["Left shoulder", "Right shoulder", "Left hip", "Right hip"]
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            points = []
            if result.pose_landmarks:
                landmarks = result.pose_landmarks.landmark
                points = [landmarks[i] for i in (11, 12, 23, 24)]
                if not all(point.visibility >= 0.6 for point in points):
                    points = []

            if points:
                height, width = frame.shape[:2]
                xs = [point.x * width for point in points]
                ys = [point.y * height for point in points]
                x = max(0, int(min(xs) - width * 0.12))
                y = max(0, int(min(ys) - height * 0.12))
                x2 = min(width, int(max(xs) + width * 0.12))
                y2 = min(height, int(max(ys) + height * 0.12))

                crop = cv2.resize(frame[y:y2, x:x2], (256, 256))
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                image = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
                image = normalize_image(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    points = model(image)[0].cpu().numpy().reshape(4, 2)

                points[:, 0] = x + points[:, 0] * (x2 - x)
                points[:, 1] = y + points[:, 1] * (y2 - y)
                frame = overlay_garment(frame, garment, points)
                cv2.rectangle(frame, (x, y), (x2, y2), (255, 180, 0), 2)

                for point, name in zip(points, names):
                    point = tuple(point.astype(int))
                    cv2.circle(frame, point, 6, (0, 255, 0), -1)
                    cv2.putText(frame, name, (point[0] + 8, point[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            else:
                cv2.putText(frame, "No person detected", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Keypoint Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        pose.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
