"""Show the trained model's shoulder and hip predictions on webcam video."""

from pathlib import Path

import cv2
import torch

from model.model import KeypointModel, normalize_image


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    model_path = project_dir / "model" / "keypoint_model.pth"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run python -m model.train first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeypointModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    person_detector = cv2.HOGDescriptor()
    person_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    labels = ("Left shoulder", "Right shoulder", "Left hip", "Right hip")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            boxes, _ = person_detector.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05,
            )

            if len(boxes) > 0:
                x, y, box_width, box_height = max(
                    boxes, key=lambda box: box[2] * box[3]
                )
                person_crop = frame[y:y + box_height, x:x + box_width]
                resized = cv2.resize(person_crop, (256, 256))
                rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                image_tensor = (
                    torch.from_numpy(rgb_image)
                    .permute(2, 0, 1)
                    .float()
                    .div(255.0)
                )
                image_tensor = normalize_image(image_tensor).unsqueeze(0).to(device)

                with torch.no_grad():
                    points = model(image_tensor)[0].cpu().numpy().reshape(4, 2)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    (255, 180, 0),
                    2,
                )
                for (point_x, point_y), label in zip(points, labels):
                    position = (
                        int(x + point_x * box_width),
                        int(y + point_y * box_height),
                    )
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
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
