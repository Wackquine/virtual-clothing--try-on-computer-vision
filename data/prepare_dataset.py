# Prepares person crops and keypoint labels from COCO Keypoints annotations.
import json
import random
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

import cv2


DATA_DIR = Path(__file__).resolve().parent
IMAGE_DIR = DATA_DIR / "coco_subset" / "images"
ANNOTATION_FILE = DATA_DIR / "coco_subset" / "annotations.json"
OUTPUT_DIR = DATA_DIR / "processed"
IMAGE_SIZE = 256

# COCO keypoint indices: left/right shoulders, then left/right hips.
KEYPOINT_INDICES = (5, 6, 11, 12)


def get_target_points(annotation):
    keypoints = annotation.get("keypoints", [])
    if len(keypoints) != 17 * 3:
        return None

    points = []
    for index in KEYPOINT_INDICES:
        x, y, visibility = keypoints[index * 3:index * 3 + 3]

        # COCO visibility 0 means the point was not labeled.
        if visibility == 0:
            return None

        points.append((x, y))

    return points


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")
    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ANNOTATION_FILE}")

    with ANNOTATION_FILE.open(encoding="utf-8") as file:
        coco = json.load(file)

    images = {image["id"]: image for image in coco["images"]}
    people_by_image = defaultdict(list)

    for annotation in coco["annotations"]:
        if annotation.get("category_id") != 1 or annotation.get("iscrowd", 0):
            continue

        points = get_target_points(annotation)
        if points is not None:
            people_by_image[annotation["image_id"]].append(
                (annotation, points)
            )

    # Split by image, so crops from the same photo cannot land in both sets.
    image_ids = list(people_by_image)
    random.Random(42).shuffle(image_ids)
    split_at = int(len(image_ids) * 0.8)
    splits = {
        "train": image_ids[:split_at],
        "val": image_ids[split_at:],
    }

    for split_name, split_image_ids in splits.items():
        records = []
        output_images = OUTPUT_DIR / "images" / split_name
        output_images.mkdir(parents=True, exist_ok=True)

        for image_id in split_image_ids:
            image_info = images[image_id]
            image_path = IMAGE_DIR / image_info["file_name"]
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Could not read image: {image_path}")

            image_height, image_width = frame.shape[:2]

            for annotation, points in people_by_image[image_id]:
                x, y, width, height = annotation["bbox"]
                x1 = max(0, floor(x))
                y1 = max(0, floor(y))
                x2 = min(image_width, ceil(x + width))
                y2 = min(image_height, ceil(y + height))

                if x2 <= x1 or y2 <= y1:
                    continue

                # Skip points outside the clipped person crop.
                if any(
                    not (x1 <= px < x2 and y1 <= py < y2)
                    for px, py in points
                ):
                    continue

                crop = frame[y1:y2, x1:x2]
                crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))

                labels = []
                for px, py in points:
                    labels.extend([
                        round((px - x1) / (x2 - x1), 6),
                        round((py - y1) / (y2 - y1), 6),
                    ])

                filename = f"{annotation['id']}.jpg"
                cv2.imwrite(str(output_images / filename), crop)

                records.append({
                    "image": f"images/{split_name}/{filename}",
                    "keypoints": labels,
                })

        with (OUTPUT_DIR / f"{split_name}.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(records, file)

        print(f"{split_name}: saved {len(records)} person crops")


if __name__ == "__main__":
    main()