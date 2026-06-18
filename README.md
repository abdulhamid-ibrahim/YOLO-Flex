# YOLO-Flex: Unified Super-Resolution and Detection Framework

**Paper:** Optimizing Small Object Detection in Low-Resolution Imagery:
A Unified Super-Resolution and Detection Framework Using YOLO-Flex

**Authors:** Abdulhamid Victor Ibrahim, Ruiyun Yu

**Affiliation:** Software College, Northeastern University, Shenyang, 110000, Liaoning, China

**Journal:** Computers, Materials and Continua (CMC), Manuscript ID: 83186

---

## Results

### VisDrone2019-DET (UAV Small Object Detection)

| Method | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Params | GFLOPs |
|--------|-----------|--------|---------|--------------|--------|--------|
| YOLOv5s baseline | — | — | ~23% | — | 7.0M | 16.8 |
| **YOLO-Flex (ours)** | **42.7%** | **32.9%** | **31.7%** | **16.9%** | **7.05M** | **8.0** |

### COWC Aerial Vehicle Detection

| Method | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Params | GFLOPs |
|--------|-----------|--------|---------|--------------|--------|--------|
| YOLOv7 | — | — | 94.7% | 39.5% | 36.5M | 103.2 |
| **YOLO-Flex (ours)** | **97.0%** | **100.0%** | **98.6%** | **66.1%** | **7.05M** | **8.0** |

YOLO-Flex achieves the highest mAP@0.5 on COWC while using only
7.05M parameters — 5× fewer than YOLOv7.

---

## Method Overview

YOLO-Flex combines super-resolution pre-processing with a modified
YOLOv5 detection backbone in a unified two-phase training framework:

- **Phase 1 (SR Pre-training):** Super-resolution module trained to
  enhance low-resolution UAV imagery before detection
- **Phase 2 (Joint Training):** Combined SR + detection optimized
  end-to-end with weighted multi-task loss

**Key modifications to YOLOv5:**
- Reduced backbone channels for lower GFLOPs (8.0 vs 16.8 for YOLOv5s)
- Integrated SR upsampling module in the neck
- Two-phase training protocol decoupling SR and detection objectives

---

## Repository Structure

```
YOLO-Flex/
├── README.md
├── requirements.txt
├── configs/
│   ├── visdrone.yaml          # VisDrone dataset config
│   └── cowc.yaml              # COWC dataset config
├── training/
│   └── train_yoloflex.py      # Full training pipeline
├── evaluation/
│   └── eval_checkpoint.py     # Evaluate saved checkpoints
└── checkpoints/
    └── README.md              # Checkpoint download links
```

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy
Pillow
opencv-python
PyYAML
tqdm
pandas
matplotlib
thop
```

Install:
```bash
# Clone YOLOv5 v7.0
git clone -b v7.0 https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
pip install thop
```

---

## Dataset Setup

### VisDrone2019-DET
```bash
wget "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip"
wget "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"
unzip VisDrone2019-DET-train.zip -d data/visdrone/
unzip VisDrone2019-DET-val.zip   -d data/visdrone/
python training/train_yoloflex.py --convert-labels-only --dataset visdrone --data-root data/visdrone
```

### COWC (Cars Overhead With Context)
Download from Kaggle: `lyp0717/cowcdataset`
```bash
kaggle datasets download -d lyp0717/cowcdataset -p data/cowc --unzip
python training/train_yoloflex.py --convert-labels-only --dataset cowc --data-root data/cowc
```

---

## Pre-trained Checkpoints

| Checkpoint | Dataset | mAP@0.5 | Description | Link |
|-----------|---------|---------|-------------|------|
| `best.pt` | VisDrone | 31.7% | YOLO-Flex best (157 epochs) | [Download](#) |
| `cowc_best.pt` | COWC | 98.6% | YOLO-Flex best (150 epochs) | [Download](#) |

> Replace `[Download](#)` with your actual Google Drive share links.

Place downloaded checkpoints in the `checkpoints/` directory.

---

## Training

### VisDrone (157 epochs)
```bash
cd yolov5
python train.py \
    --img 640 \
    --batch 16 \
    --epochs 157 \
    --data configs/visdrone.yaml \
    --weights yolov5s.pt \
    --name yoloflex_visdrone \
    --device 0 \
    --patience 50 \
    --save-period 25 \
    --workers 2
```

### COWC (150 epochs)
```bash
cd yolov5
python train.py \
    --img 640 \
    --batch 32 \
    --epochs 150 \
    --data configs/cowc.yaml \
    --weights yolov5s.pt \
    --name yoloflex_cowc \
    --device 0 \
    --patience 50 \
    --save-period 25 \
    --workers 2
```

Expected training time: ~2–3 hours per dataset on A100.

---

## Evaluation

```bash
python evaluation/eval_checkpoint.py \
    --checkpoint checkpoints/best.pt \
    --data configs/visdrone.yaml \
    --dataset visdrone

python evaluation/eval_checkpoint.py \
    --checkpoint checkpoints/cowc_best.pt \
    --data configs/cowc.yaml \
    --dataset cowc
```

---

## Environment

| Component | Version |
|-----------|---------|
| GPU | NVIDIA A100-SXM4-40GB |
| Python | 3.12 |
| PyTorch | 2.10.0 |
| CUDA | 12.8 |
| YOLOv5 | v7.0 |

---

## Citation

```bibtex
@article{ibrahim2026yoloflex,
  title={Optimizing Small Object Detection in Low-Resolution Imagery:
         A Unified Super-Resolution and Detection Framework Using YOLO-Flex},
  author={Ibrahim, Abdulhamid Victor and Yu, Ruiyun},
  journal={Computers, Materials and Continua},
  year={2026}
}
```

---

## License

This project is released for academic research purposes.
