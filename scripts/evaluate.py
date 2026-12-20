from ultralytics import YOLO
from pathlib import Path
import cv2, time, csv, numpy as np

DATA = "VisDrone_YOLO/visdrone.yaml"
WEIGHTS = "runs/visdrone/yolov8n_finetuned/weights/best.pt"
IMG_SIZE = 640

def main():
    if not Path("VisDrone_YOLO/images/test").exists():
        raise FileNotFoundError("No labelled test split. See README.")
    model = YOLO(WEIGHTS)
    m = model.val(data=DATA, split="test", imgsz=IMG_SIZE, batch=8,
                  workers=4, plots=True, project="runs/evaluation")
    imgs = sorted(Path("VisDrone_YOLO/images/test").glob("*.jpg"))
    times = []
    for p in imgs[:50]:
        im = cv2.imread(str(p))
        if im is None: continue
        t = time.perf_counter()
        model.predict(im, imgsz=IMG_SIZE, verbose=False)
        times.append((time.perf_counter()-t)*1000)
    ms = float(np.mean(times)) if times else None
    row = {"model":"YOLOv8n fine-tuned", "precision":float(m.box.mp),
           "recall":float(m.box.mr), "mAP50":float(m.box.map50),
           "mAP50_95":float(m.box.map), "inference_ms":ms,
           "FPS":1000/ms if ms else None}
    with open("finetuned_metrics.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=row.keys()); w.writeheader(); w.writerow(row)
    print(row)

if __name__ == "__main__": main()
