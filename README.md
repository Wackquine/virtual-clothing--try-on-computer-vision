# Virtual Clothing Try-On

## Folders

- `assets/` — future garment OBJ files and JSON fit settings.
- `data/` — COCO annotation preparation and prepared-data loading.
- `model/` — keypoint model, training, and evaluation.
- `core/` — webcam inference, body ratios, fit, rendering, and HUD.

## Webcam preview

Run `main.py` to check that the webcam opens and displays a live video.
Press **Q** to close the window.

## Keypoint model

The keypoint model uses a pretrained MobileNetV2 backbone with a custom
coordinate-prediction head. Its first training run downloads the pretrained
weights if they are not already cached.

Train the model on the prepared data, then measure its validation error:

```text
python -m model.train
python -m model.evaluate
```

To try the trained model with your webcam:

```text
python -m core.inference
```

The webcam step uses OpenCV's pedestrian detector to crop a person before
predicting shoulder and hip points. Press **Q** to close the window.

Install the Python packages with:

```text
pip install -r requirements.txt
```

Blender is installed separately and will be needed later to create OBJ garments.