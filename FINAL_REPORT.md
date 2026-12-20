# AI 375 Assignment 2: Small Object Detection Using YOLOv8 on VisDrone

## 1. Executive Summary
Fine-tuning **YOLOv8n** for 50 epochs on the VisDrone2019-DET dataset (6,471 train, 548 val, 1,610 test-dev images across 10 classes) substantially improved small-object and aerial detection over the pretrained COCO baseline:
- **mAP@0.5:** 0.0106 (baseline) -> **0.2562** (fine-tuned)
- **mAP@0.5:0.95:** 0.0051 (baseline) -> **0.1419** (fine-tuned)
- **Precision / Recall:** 0.0245 / 0.1287 -> **0.3843 / 0.2860**
- **Measured 50-image latency (FP16, RTX 5060 Ti):** 7.77 ms (128.6 FPS) baseline vs. 11.86 ms (84.3 FPS) fine-tuned; validator per-image inference measured at ~1.0?1.4 ms.

## 2. Environment & Dataset Setup
- **Hardware:** AMD Ryzen 7 7700, NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), 16 GB RAM, 512 GB NVMe SSD, 1 TB HDD.
- **Software:** Windows PowerShell, Anaconda `(base)`, Python 3.14.6, PyTorch 2.11.0+cu128, Ultralytics 8.4.250, OpenCV.
- **Dataset Conversion (`scripts/prepare_visdrone.py`):** Handled nested `VisDrone2019-DET-*` folders, converted annotations `1-10` to `0-9` YOLO format, linked/referenced images to avoid NVMe duplication, and generated `VisDrone_YOLO/visdrone.yaml`.
- **High-Density Test Handling:** Test images reach up to 461 instances (`max_det` raised automatically from 300 to 461 during evaluation to avoid recall truncation).

## 3. Baseline vs. Fine-Tuned Evaluation (Test Split)
| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (50-img) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n Baseline (COCO) | 0.0245 | 0.1287 | 0.0106 | 0.0051 | 7.77 ms | 128.6 |
| YOLOv8n Fine-Tuned (50 ep) | 0.3843 | 0.2860 | 0.2562 | 0.1419 | 11.86 ms | 84.3 |

### Key Troubleshooting Notes
- **Duplicate OpenMP runtime (`libiomp5md.dll`):** Resolved by setting `KMP_DUPLICATE_LIB_OK=TRUE` and using `workers=0` in `scripts/train.py` to prevent DataLoader worker crashes on Windows.
- **Checkpoint path:** Best weights saved to `runs/visdrone/yolov8n_finetuned-2/weights/best.pt` (6.5 MB, 1.543 hours training time).

## 4. Per-Class Observations & Error Analysis
- **Strongest classes:** `car` and `bus` achieve the highest accuracy due to larger apparent pixel footprints and higher sample counts.
- **Weakest classes:** `bicycle`, `people`, and `tricycle`/`awning-tricycle` suffer from extreme small-scale pixel sizes, occlusion, and class imbalance in drone viewpoints.

## 5. Qualitative Visual Results
Side-by-side comparisons (`1_baseline.jpg`?`5_baseline.jpg` vs. `1_finetuned.jpg`?`5_finetuned.jpg`) are saved in `visual_results/` (`conf=0.25`, `imgsz=640`). Fine-tuned predictions recover dense vehicle and pedestrian clusters missed by the COCO baseline.

## 6. Live Demo & Submission Readiness
- **Webcam script:** `scripts/webcam_demo.py` (press `q` to quit).
- **Metrics CSVs:** `runs/evaluation/baseline_metrics.csv` and `runs/evaluation/finetuned_metrics.csv`.
- **Template reference:** `REPORT_TEMPLATE.md` preserved alongside this completed report.
