# Spine YOLOv8 Detector

YOLOv8-based detector for locating vertebra regions in spine MRI/X-ray images.

The dataset used during development contains Pascal VOC XML annotations. The
repository only includes code; image data, CSV files, trained weights, and
generated outputs are intentionally excluded.

## Classes

```text
T1, T2, L1, L2, L3, L4, L5, S1, S2
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build that matches your local
driver and CUDA version. The current development environment was tested with an
RTX 3070 and CUDA-enabled PyTorch.

## Prepare Dataset

Convert Pascal VOC XML annotations into YOLO format:

```bash
.venv/Scripts/python.exe export_yolo_dataset.py \
  --data-dir 완 \
  --output-dir outputs/yolo_dataset \
  --val-ratio 0.2
```

By default, images are symlinked into the YOLO dataset folder. Use
`--copy-images` if symlinks are not suitable for your environment.

Generated structure:

```text
outputs/yolo_dataset/
  images/train/
  images/val/
  labels/train/
  labels/val/
  spine.yaml
```

## Train

```bash
.venv/Scripts/python.exe train_yolov8.py \
  --data outputs/yolo_dataset/spine.yaml \
  --model yolov8n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device cuda
```

Training outputs are saved under `runs/spine_yolov8/`.

## Evaluate

```bash
.venv/Scripts/python.exe evaluate_yolov8.py \
  --weights runs/spine_yolov8/train/weights/best.pt \
  --data outputs/yolo_dataset/spine.yaml \
  --device cuda
```

## Predict

```bash
.venv/Scripts/python.exe predict_yolov8.py \
  --weights runs/spine_yolov8/train/weights/best.pt \
  --source path/to/image_or_folder \
  --device cuda
```

Prediction images and YOLO-format text outputs are saved under
`runs/spine_yolov8/predict/`.

## Repository Policy

The following files are not committed:

- raw image folders
- CSV metadata files
- trained weights
- generated datasets
- experiment outputs
- virtual environments
