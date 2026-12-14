# Pipeline Explanation

This guide explains how `pipeline_demo.py` prepares an image, predicts body points, calculates body proportions, and checks a shirt size.

## 1. Load and display the image

The program reads the image path from the command line. If no path is provided, it uses the default image. The image is already cropped, so the torso is the main subject. The crop should include both shoulders and both hips.

Main code: `image = cv2.imread(str(image_file))` and `crop = image`.

## 2. Resize the image

The image is resized to 224 by 224 pixels so every input has the same size: `small = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)`.

## 3. Show training augmentation

During training, `ColorJitter` makes small changes to brightness, contrast, saturation, and hue. This helps the model learn torso structure instead of memorizing clothing colors or lighting. The pipeline shows an augmentation preview, but does not use that preview for inference.

Example: `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)`.

## 4. Convert the image to a tensor

OpenCV reads BGR images, but the model uses RGB. The pixels are changed from 0 to 255 into 0 to 1: `rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)` and `base_tensor = torch.tensor(rgb).permute(2, 0, 1).float() / 255`.

`permute` changes the image layout from height, width, channels to channels, height, width.

## 5. Normalize the image

The pretrained MobileNetV2 model expects normalized images. The same function is used in the dataset and the pipeline: `image_tensor = normalize_image(base_tensor)`.

The batch dimension is added with `model_input = image_tensor.unsqueeze(0)`. The model input shape is `(1, 3, 224, 224)`, meaning one image, three RGB channels, and an image size of 224 by 224.

## 6. Load and run the model

The trained weights are loaded with `model.load_state_dict(...)`, and `model.eval()` puts the model in evaluation mode.

The model predicts eight normalized values. These become four points with x and y coordinates: left shoulder, right shoulder, left hip, and right hip.

Main code: `normalized_points = model(model_input)[0].cpu().numpy().reshape(4, 2)`.

Each coordinate is between 0 and 1. A coordinate of 0.5 means halfway across or halfway down the image.

## 7. Convert points to pixels

Normalized points are converted to image pixels with `points = normalized_points * [width, height]`. This allows the points to be drawn on the original crop.

## 8. Calculate body distances

The distance function uses the Euclidean formula: `distance = sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)`.

Shoulder width is the distance between the two shoulder points: `shoulder_width = distance(left_shoulder, right_shoulder)`.

Hip width is the distance between the two hip points: `hip_width = distance(left_hip, right_hip)`.

Torso length is the distance between the center of the shoulders and the center of the hips: `torso_length = distance(shoulder_center, hip_center)`.

## 9. Calculate ratios

Ratios reduce the effect of camera distance. The main calculations are:

`torso_ratio = torso_length / shoulder_width`

`hip_ratio = hip_width / shoulder_width`

`shoulder_ratio = shoulder_width / crop_size`

Example: if torso length is 300 pixels and shoulder width is 200 pixels, the torso ratio is `300 / 200 = 1.50`. This means the torso is 1.5 times the shoulder width.

## 10. Check the shirt size

The ratios are compared with the ranges in `assets/shirt_sizes.json`. A value below the range is `TOO LOOSE`, a value above the range is `TOO TIGHT`, and a value inside the range is `GOOD FIT`.

If at least two measurements are too tight, the system recommends a larger size. If at least two are too loose, it recommends a smaller size. Otherwise, it reports that the selected size fits.

## 11. Display and save the result

The pipeline draws green circles for the keypoints and lines across the shoulders, hips, and torso. It displays the calculated widths, length, and ratios. The calculation details are also printed in the terminal.

The final image is saved with `cv2.imwrite(str(output_file), result)` as `pipeline_output.jpg`.

## Complete sequence

`Input image -> cropped torso -> resize -> BGR to RGB -> tensor conversion -> normalization -> keypoint prediction -> pixel conversion -> distance calculation -> ratio calculation -> shirt size comparison -> final output`

## Important note

The system uses pixels and ratios, not true centimeters. Centimeter measurements require a known reference object or camera calibration. Ratios make the result less dependent on the person’s distance from the camera.
