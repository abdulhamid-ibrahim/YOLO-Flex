"""
YOLO-Flex Training Pipeline
============================
Optimizing Small Object Detection in Low-Resolution Imagery:
A Unified Super-Resolution and Detection Framework Using YOLO-Flex

Authors: Abdulhamid Victor Ibrahim, Ruiyun Yu
Affiliation: Software College, Northeastern University, Shenyang, China
Journal: Computers, Materials and Continua (CMC), Manuscript ID: 83186

This script handles:
1. Dataset label conversion (VisDrone native → YOLO format)
2. COWC annotation conversion (CSV → YOLO format)
3. Full training via YOLOv5 v7.0 train.py

Usage:
    # Convert labels only (run once before training)
    python train_yoloflex.py --convert-labels-only --dataset visdrone --data-root data/visdrone
    python train_yoloflex.py --convert-labels-only --dataset cowc --data-root data/cowc

    # Train on VisDrone
    python train_yoloflex.py --dataset visdrone --data-root data/visdrone --epochs 157

    # Train on COWC
    python train_yoloflex.py --dataset cowc --data-root data/cowc --epochs 150 --batch-size 32
"""

import os
import sys
import glob
import shutil
import random
import argparse
import subprocess
import time
from pathlib import Path


# ─────────────────────────────────────────────────────────
# VisDrone Label Conversion
# ─────────────────────────────────────────────────────────
def convert_visdrone_labels(data_root: str):
    """
    Convert VisDrone annotations to YOLO format.

    VisDrone format: x1,y1,w,h,score,category_id,truncation,occlusion
    YOLO format:     class_id cx cy nw nh  (normalized)

    Categories (1-indexed in VisDrone, 0-indexed in YOLO):
        1→0: pedestrian, 2→1: people, 3→2: bicycle, 4→3: car
        5→4: van, 6→5: truck, 7→6: tricycle, 8→7: awning-tricycle
        9→8: bus, 10→9: motor
    """
    from PIL import Image

    for split in ['VisDrone2019-DET-train', 'VisDrone2019-DET-val']:
        ann_dir = os.path.join(data_root, split, 'annotations')
        img_dir = os.path.join(data_root, split, 'images')
        lbl_dir = os.path.join(data_root, split, 'labels')
        os.makedirs(lbl_dir, exist_ok=True)

        ann_files = sorted(glob.glob(os.path.join(ann_dir, '*.txt')))
        converted = skipped = 0

        for ann_path in ann_files:
            name = os.path.basename(ann_path).replace('.txt', '')
            img_path = os.path.join(img_dir, name + '.jpg')
            if not os.path.exists(img_path):
                skipped += 1
                continue

            img = Image.open(img_path)
            img_w, img_h = img.size
            lines = []

            for line in open(ann_path).readlines():
                p = line.strip().split(',')
                if len(p) < 6:
                    continue
                x1, y1, bw, bh = int(p[0]), int(p[1]), int(p[2]), int(p[3])
                cat_id = int(p[5])
                if cat_id not in range(1, 11) or bw <= 0 or bh <= 0:
                    continue
                cx = max(0.0, min(1.0, (x1 + bw / 2) / img_w))
                cy = max(0.0, min(1.0, (y1 + bh / 2) / img_h))
                nw = max(0.0, min(1.0, bw / img_w))
                nh = max(0.0, min(1.0, bh / img_h))
                lines.append(f"{cat_id - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            with open(os.path.join(lbl_dir, name + '.txt'), 'w') as f:
                f.write('\n'.join(lines))
            converted += 1

        print(f"  {split}: {converted} converted, {skipped} skipped")


# ─────────────────────────────────────────────────────────
# COWC Label Conversion
# ─────────────────────────────────────────────────────────
def convert_cowc_labels(data_root: str, val_split: float = 0.22,
                         max_images: int = 5000, seed: int = 42):
    """
    Convert COWC CSV annotations to YOLO format and create train/val split.

    COWC annotation format: image_name, xmin, ymin, xmax, ymax
    Single class: car (class_id = 0)

    Args:
        data_root:  root directory containing COWC images and CSV
        val_split:  fraction of images for validation (default 0.22 → 71/319)
        max_images: cap on total images used
        seed:       random seed for reproducible split
    """
    import cv2
    import pandas as pd

    src = Path(data_root)
    out = src / 'yolo_format'

    for split in ['train', 'val']:
        (out / split / 'images').mkdir(parents=True, exist_ok=True)
        (out / split / 'labels').mkdir(parents=True, exist_ok=True)

    # Find all images
    all_imgs = list(src.rglob('*.jpg')) + list(src.rglob('*.png'))
    print(f"  Total COWC images found: {len(all_imgs)}")

    # Find CSV annotation file
    csv_files = list(src.rglob('*.csv'))
    if not csv_files:
        print("  ERROR: No CSV annotation file found")
        return

    # Load annotations
    ann_data = {}
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            cols = df.columns.tolist()
            print(f"  CSV columns: {cols}")

            # Identify column names flexibly
            img_col  = next((c for c in cols if any(k in c.lower()
                             for k in ['image', 'file', 'name'])), cols[0])
            xmin_col = next((c for c in cols if any(k in c.lower()
                             for k in ['xmin', 'x_min', 'left'])), None)
            ymin_col = next((c for c in cols if any(k in c.lower()
                             for k in ['ymin', 'y_min', 'top'])), None)
            xmax_col = next((c for c in cols if any(k in c.lower()
                             for k in ['xmax', 'x_max', 'right'])), None)
            ymax_col = next((c for c in cols if any(k in c.lower()
                             for k in ['ymax', 'y_max', 'bottom'])), None)

            if None in [xmin_col, ymin_col, xmax_col, ymax_col]:
                print(f"  Could not identify bounding box columns in {csv_file}")
                continue

            for _, row in df.iterrows():
                img_name = str(row[img_col])
                if img_name not in ann_data:
                    ann_data[img_name] = []
                ann_data[img_name].append([
                    float(row[xmin_col]), float(row[ymin_col]),
                    float(row[xmax_col]), float(row[ymax_col])
                ])
        except Exception as e:
            print(f"  Error reading {csv_file}: {e}")

    # Match images to annotations
    matched = []
    for img_path in all_imgs:
        name = img_path.name
        stem = img_path.stem
        if name in ann_data or stem in ann_data:
            key = name if name in ann_data else stem
            matched.append((img_path, ann_data[key]))

    print(f"  Matched image-annotation pairs: {len(matched)}")
    if not matched:
        print("  ERROR: No matched pairs. Check CSV image name format.")
        return

    # Shuffle and cap
    random.seed(seed)
    random.shuffle(matched)
    matched = matched[:max_images]

    # Split
    n_val = int(len(matched) * val_split)
    splits = {
        'val':   matched[:n_val],
        'train': matched[n_val:]
    }

    for split_name, pairs in splits.items():
        for img_path, boxes in pairs:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            dst_img = out / split_name / 'images' / img_path.name
            shutil.copy2(str(img_path), str(dst_img))

            yolo_lines = []
            for xmin, ymin, xmax, ymax in boxes:
                bw = xmax - xmin
                bh = ymax - ymin
                if bw <= 0 or bh <= 0:
                    continue
                cx = max(0.0, min(1.0, (xmin + bw / 2) / w))
                cy = max(0.0, min(1.0, (ymin + bh / 2) / h))
                nw = max(0.0, min(1.0, bw / w))
                nh = max(0.0, min(1.0, bh / h))
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            lbl_path = out / split_name / 'labels' / (img_path.stem + '.txt')
            with open(lbl_path, 'w') as f:
                f.write('\n'.join(yolo_lines))

        print(f"  {split_name}: {len(pairs)} images")

    print(f"  COWC YOLO format saved to: {out}")
    return str(out)


# ─────────────────────────────────────────────────────────
# PyTorch Compatibility Patch
# ─────────────────────────────────────────────────────────
def patch_yolov5_for_pytorch26(yolov5_dir: str):
    """
    Patch YOLOv5 v7.0 for PyTorch >= 2.6 compatibility.
    PyTorch 2.6 changed default weights_only=True in torch.load,
    which breaks YOLOv5's checkpoint loading.
    """
    import re

    files_to_patch = [
        'models/experimental.py',
        'utils/general.py',
        'utils/torch_utils.py',
        'train.py',
        'val.py',
        'detect.py',
    ]

    total = 0
    for filepath in files_to_patch:
        full_path = os.path.join(yolov5_dir, filepath)
        if not os.path.exists(full_path):
            continue

        content = open(full_path).read()
        original = content

        # Fix map_location='cpu' pattern
        content = content.replace(
            "map_location='cpu')",
            "map_location='cpu', weights_only=False)")
        content = content.replace(
            'map_location="cpu")',
            'map_location="cpu", weights_only=False)')

        # Fix map_location=device pattern
        content = content.replace(
            "map_location=device)",
            "map_location=device, weights_only=False)")

        # Fix map_location=torch.device pattern — avoid double-patching
        content = content.replace(
            "map_location=torch.device('cpu', weights_only=False))",
            "map_location=torch.device('cpu'), weights_only=False)")
        content = content.replace(
            'map_location=torch.device("cpu", weights_only=False))',
            'map_location=torch.device("cpu"), weights_only=False)')

        if content != original:
            with open(full_path, 'w') as f:
                f.write(content)
            total += 1

    print(f"  Patched {total} files for PyTorch 2.6 compatibility")


# ─────────────────────────────────────────────────────────
# Main Training Entry Point
# ─────────────────────────────────────────────────────────
def train(args):
    """Run YOLO-Flex training via YOLOv5 train.py."""

    yolov5_dir = args.yolov5_dir

    # Clone YOLOv5 if not present
    if not os.path.exists(yolov5_dir):
        print(f"Cloning YOLOv5 v7.0 to {yolov5_dir}...")
        subprocess.run([
            'git', 'clone', '-b', 'v7.0',
            'https://github.com/ultralytics/yolov5.git',
            yolov5_dir
        ], check=True)
        subprocess.run(['pip', 'install', '-r',
                        os.path.join(yolov5_dir, 'requirements.txt'), '-q'])

    # Apply PyTorch 2.6 patch
    print("Applying PyTorch compatibility patch...")
    patch_yolov5_for_pytorch26(yolov5_dir)

    # Resolve data config path
    data_yaml = os.path.abspath(
        args.data_yaml or f'configs/{args.dataset}.yaml')

    # Download pretrained weights
    weights_path = os.path.join(yolov5_dir, 'yolov5s.pt')
    if not os.path.exists(weights_path):
        print("Downloading YOLOv5s pretrained weights...")
        subprocess.run([
            'wget', '-q',
            'https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt',
            '-O', weights_path
        ])

    # Build training command
    cmd = [
        'python', '-W', 'ignore', 'train.py',
        '--img',          str(args.imgsz),
        '--batch',        str(args.batch_size),
        '--epochs',       str(args.epochs),
        '--data',         data_yaml,
        '--weights',      args.resume or 'yolov5s.pt',
        '--name',         f'yoloflex_{args.dataset}',
        '--exist-ok',
        '--device',       '0',
        '--patience',     '50',
        '--save-period',  '25',
        '--workers',      '2',
        '--noplots',
    ]

    if args.resume:
        print(f"Resuming from: {args.resume}")
    else:
        print(f"Starting fresh training from yolov5s.pt")

    print(f"\nTraining configuration:")
    print(f"  Dataset:    {args.dataset}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Data YAML:  {data_yaml}")
    print(f"\nStarting training at {time.strftime('%H:%M:%S')}...")
    print("-" * 55)

    os.chdir(yolov5_dir)
    result = subprocess.run(cmd)

    if result.returncode == 0:
        best_pt = f'runs/train/yoloflex_{args.dataset}/weights/best.pt'
        print(f"\nTraining complete. Best checkpoint: {best_pt}")
        print(f"Evaluate with:")
        print(f"  python evaluation/eval_checkpoint.py \\")
        print(f"      --checkpoint {best_pt} \\")
        print(f"      --data {data_yaml}")
    else:
        print(f"\nTraining failed with return code {result.returncode}")


# ─────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO-Flex Training')
    parser.add_argument('--dataset',      type=str, default='visdrone',
                        choices=['visdrone', 'cowc'],
                        help='Dataset to train on')
    parser.add_argument('--data-root',    type=str, default=None,
                        help='Root directory of the dataset')
    parser.add_argument('--data-yaml',    type=str, default=None,
                        help='Path to dataset YAML (overrides --dataset)')
    parser.add_argument('--yolov5-dir',   type=str, default='/content/yolov5',
                        help='Path to YOLOv5 v7.0 clone')
    parser.add_argument('--epochs',       type=int, default=None,
                        help='Number of epochs (default: 157 for visdrone, 150 for cowc)')
    parser.add_argument('--batch-size',   type=int, default=None,
                        help='Batch size (default: 16 for visdrone, 32 for cowc)')
    parser.add_argument('--imgsz',        type=int, default=640)
    parser.add_argument('--resume',       type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--convert-labels-only', action='store_true',
                        help='Only convert labels, then exit')
    args = parser.parse_args()

    # Set dataset-specific defaults
    if args.epochs is None:
        args.epochs = 157 if args.dataset == 'visdrone' else 150
    if args.batch_size is None:
        args.batch_size = 16 if args.dataset == 'visdrone' else 32

    if args.convert_labels_only:
        print(f"Converting {args.dataset} labels...")
        if args.dataset == 'visdrone':
            convert_visdrone_labels(args.data_root or 'data/visdrone')
        elif args.dataset == 'cowc':
            convert_cowc_labels(args.data_root or 'data/cowc')
        print("Done.")
    else:
        train(args)
