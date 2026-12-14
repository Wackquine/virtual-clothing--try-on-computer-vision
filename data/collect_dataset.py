import json
from pathlib import Path

import cv2


split = input("Enter dataset split (train or val): ").strip().lower()
if split not in ("train", "val"):
    raise ValueError("Split must be train or val")

folder = Path(__file__).parent / "processed"
#image_folder = folder / "images" / "camera" / split
image_folder = folder / "images_testing" / "camera" / split
image_folder.mkdir(parents=True, exist_ok=True)

for file in image_folder.glob(split + "_*.jpg"):
    file.unlink()

manifest_file = folder / (split + "test" + ".json")
if manifest_file.exists():
    manifest_file.unlink()

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open camera")

points = []
samples = []
paused = False
frame = None
names = ["Left shoulder", "Right shoulder", "Left hip", "Right hip"]


def click(event, x, y, flags, data):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))


window = "Collect Dataset"
cv2.namedWindow(window)
cv2.setMouseCallback(window, click)

print("Stand inside the cropped camera frame.")
print("Click left shoulder, right shoulder, left hip, right hip.")
print("S = save, C = clear, P = pause, Q = quit")

try:
    while True:
        if not paused or frame is None:
            success, camera_frame = camera.read()
            if not success:
                break

            height, width = camera_frame.shape[:2]
            size = min(height, width)
            left = (width - size) // 2
            top = (height - size) // 2
            frame = camera_frame[top:top + size, left:left + size]

        screen = frame.copy()
        for i, (x, y) in enumerate(points):
            cv2.circle(screen, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(screen, names[i], (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.putText(screen, f"Samples: {len(samples)}  Points: {len(points)}/4",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(screen, "S save | C clear | P pause | Q quit",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(window, screen)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("c"):
            points.clear()
        if key == ord("s"):
            if len(points) != 4:
                print("Click all four points first")
                continue

            height, width = frame.shape[:2]
            filename = f"{split}_{len(samples):05d}.jpg"
            cv2.imwrite(str(image_folder / filename), cv2.resize(frame, (256, 256)))

            labels = []
            for x, y in points:
                labels += [round(x / width, 6), round(y / height, 6)]
            samples.append({
                "image": f"images/camera/{split}/{filename}",
                "keypoints": labels,
            })
            print("Saved", filename)
            points.clear()
finally:
    camera.release()
    cv2.destroyAllWindows()

with manifest_file.open("w", encoding="utf-8") as file:
    json.dump(samples, file, indent=2)

print("Saved", len(samples), "samples")
