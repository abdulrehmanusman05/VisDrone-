from pathlib import Path
import time, csv, cv2, numpy as np, torch
from ultralytics import YOLO

BASE = Path(r"C:\Users\pc\Desktop\Visdrone Assignment")
DATA = str(BASE / "VisDrone_YOLO" / "visdrone.yaml")
TEST_DIR = BASE / "VisDrone_YOLO" / "images" / "test"
OUT_DIR = BASE / "YOLOv8_VisDrone_Assignment_Solution" / "runs" / "evaluation"
IMG_SIZE = 640

# COCO class IDs -> VisDrone YOLO IDs (0:pedestrian,1:people,2:bicycle,3:car,5:truck,8:bus,9:motor)
COCO_TO_VISDRONE = {0: 0, 1: 2, 2: 3, 3: 9, 5: 8, 7: 5}

def measure_fps(model, imgs, n=50):
    times = []
    for p in imgs[:n]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        t0 = time.perf_counter()
        model.predict(im, imgsz=IMG_SIZE, device=0, half=True, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    ms = float(np.mean(times)) if times else 0.0
    return ms, (1000.0 / ms if ms > 0 else 0.0)

def eval_baseline():
    model = YOLO("yolov8n.pt")
    m = model.val(
        data=DATA, split="test", imgsz=IMG_SIZE, batch=8, workers=4,
        device=0, half=True, plots=True, project=str(OUT_DIR), name="baseline_coco_raw", exist_ok=True
    )
    # Also run mapped prediction check on first 200 test images for fair taxonomy audit
    imgs = sorted(TEST_DIR.glob("*.jpg"))
    mapped_preds = 0
    for p in imgs[:200]:
        res = model.predict(str(p), imgsz=IMG_SIZE, device=0, half=True, verbose=False)[0]
        cls_ids = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.array([])
        mapped_preds += sum(1 for c in cls_ids if c in COCO_TO_VISDRONE)
    ms, fps = measure_fps(model, imgs, n=50)
    row = {
        "model": "YOLOv8n baseline (COCO val)",
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "inference_ms": ms,
        "FPS": fps,
        "mapped_dets_first200": mapped_preds,
    }
    csv_path = OUT_DIR / "baseline_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        w.writeheader()
        w.writerow(row)
    print("Saved:", csv_path)
    print(row)

if __name__ == "__main__":
    eval_baseline()
