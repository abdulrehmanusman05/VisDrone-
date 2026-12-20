# VisDrone-
YOLOv8 VISDRONE ASSIGNMENT - EXECUTION GUIDE

1. Install Python 3.10/3.11 and a CUDA-compatible PyTorch build.
   In the project directory:
       pip install -r requirements.txt

2. Download the VisDrone DET dataset from the source in the assignment.
   Extract labelled folders under dataset_raw/ with these names:
       VisDrone2019-DET-train
       VisDrone2019-DET-val
       VisDrone2019-DET-test (optional, only if annotations are provided)
   Each split needs an annotations/ folder. Images can be in images/ or at
   the split root.

3. Convert VisDrone annotations to YOLO format:
       python scripts/prepare_visdrone.py

   Original categories 1-10 become YOLO IDs 0-9. Ignore regions (0) and
   category 11 ("others") are excluded.

4. Train:
       python scripts/train.py
   Settings: YOLOv8n, 50 epochs, batch 8, image size 640, AdamW,
   learning rate 0.001, workers 4, seed 42.
   Best weights:
       runs/visdrone/yolov8n_finetuned/weights/best.pt

5. Evaluate:
       python scripts/evaluate.py
   Creates finetuned_metrics.csv and evaluation plots.

6. Save five baseline and fine-tuned test detections:
       python scripts/visualize.py
   Output folder: visual_results/

7. Real-time webcam demo:
       python scripts/webcam_demo.py
   Record a 15-20 second screen capture with bounding boxes, class labels,
   confidence scores and FPS.

DATASET WARNING
The official test-dev split may not provide public ground-truth annotations.
Do not calculate precision/recall/mAP on unlabelled images. If no labelled
test split exists, create a fixed held-out test subset from labelled data
before training. Document exact split sizes and do not train on test images.

FAIR BASELINE WARNING
The pretrained yolov8n.pt uses COCO's 80-class taxonomy; VisDrone uses
10 different categories. Raw baseline and fine-tuned validation metrics
are not directly comparable unless predictions and ground truth are mapped
to the same shared categories. A defensible common subset is person,
bicycle, car, truck, bus and motorcycle. Explain the mapping and excluded
classes in the report. Do not present mismatched-class metrics as a fair
comparison.

Record the actual dataset version, split counts, software versions, GPU,
random seed and measured results. Never fabricate metrics.
