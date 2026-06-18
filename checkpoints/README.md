# Checkpoints

Checkpoint `.pt` files are not stored in this repository due to
GitHub's 100MB file size limit. Download them from Google Drive
using the links below.

## Available Checkpoints

| Checkpoint | Dataset | mAP@0.5 | mAP@0.5:0.95 | Epochs | Link |
|-----------|---------|---------|--------------|--------|------|
| `best.pt` | VisDrone2019-DET | 31.7% | 16.9% | 157 | [Download]([#](https://drive.google.com/file/d/1sKisLqxXm3p3Gkslw6UsSmQSb2rhPNkU/view?usp=drive_link)) |
| `cowc_best.pt` | COWC | 98.6% | 66.1% | 150 | [Download]([#](https://drive.google.com/file/d/1Yc0FyE-OQYdSbyA4lnP9uDoZChAu4tMK/view?usp=drive_link)) |

> Replace `[Download](#)` with your actual Google Drive share links.

## Using a Downloaded Checkpoint

Place the `.pt` file in this directory, then run:

```bash
# VisDrone evaluation
python evaluation/eval_checkpoint.py \
    --checkpoint checkpoints/best.pt \
    --data configs/visdrone.yaml \
    --dataset visdrone

# COWC evaluation
python evaluation/eval_checkpoint.py \
    --checkpoint checkpoints/cowc_best.pt \
    --data configs/cowc.yaml \
    --dataset cowc
```

## Reproducing From Scratch

```bash
# 1. Clone YOLOv5 v7.0
git clone -b v7.0 https://github.com/ultralytics/yolov5.git
pip install -r yolov5/requirements.txt thop

# 2. Download and prepare VisDrone
python training/train_yoloflex.py --convert-labels-only \
    --dataset visdrone --data-root data/visdrone

# 3. Train VisDrone (157 epochs, ~2-3 hrs on A100)
python training/train_yoloflex.py --dataset visdrone \
    --data-root data/visdrone

# 4. Download and prepare COWC
python training/train_yoloflex.py --convert-labels-only \
    --dataset cowc --data-root data/cowc

# 5. Train COWC (150 epochs, ~1-2 hrs on A100)
python training/train_yoloflex.py --dataset cowc \
    --data-root data/cowc
```
