"""Show the trained model's shoulder and hip predictions on webcam video."""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from model.model import KeypointModel, normalize_image
from core.renderer import load_garment, overlay_garment


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    model_path = project_dir / "model" / "keypoint_model.pth"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run python -m model.train first."
        )
    garment = load_garment(project_dir / "assets" / "shirt.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeypointModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    labels = ("Left shoulder", "Right shoulder", "Left hip", "Right hip")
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
                raise RuntimeError("Could not read a frame from the webcam.")

            pose_result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if pose_result.pose_landmarks:
                height, width = frame.shape[:2]
                landmarks = pose_result.pose_landmarks.landmark
                selected = [landmarks[index] for index in (11, 12, 23, 24)]
                if not all(point.visibility >= 0.6 for point in selected):
                    selected = []

            else:
                selected = []

            if selected:
                xs = [point.x * width for point in selected]
                ys = [point.y * height for point in selected]
                x = max(0, int(min(xs) - width * 0.12))
                y = max(0, int(min(ys) - height * 0.12))
                x2 = min(width, int(max(xs) + width * 0.12))
                y2 = min(height, int(max(ys) + height * 0.12))
                box_width = x2 - x
                box_height = y2 - y
                person_crop = frame[y:y2, x:x2]
                resized = cv2.resize(person_crop, (256, 256))
                rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                image_tensor = (
                    torch.from_numpy(rgb_image)
                    .permute(2, 0, 1)
                    .float()
                    .div(255.0)
                )
                image_tensor = normalize_image(image_tensor).unsqueeze(0).to(device)

                with torch.inference_mode():
                    points = model(image_tensor)[0].cpu().numpy().reshape(4, 2)

                pixel_points = np.column_stack((
                    x + points[:, 0] * box_width,
                    y + points[:, 1] * box_height,
                ))
                frame = overlay_garment(frame, garment, pixel_points)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    (255, 180, 0),
                    2,
                )
                for (point_x, point_y), label in zip(points, labels):
                    position = (int(point_x), int(point_y))
                    cv2.circle(frame, position, 6, (0, 255, 0), -1)
                    cv2.putText(
                        frame,
                        label,
                        (position[0] + 8, position[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                    )
            else:
                cv2.putText(
                    frame,
                    "No person detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Keypoint Detection - Press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        pose.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
