import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE = Path(r"C:\Users\pc\Desktop\Visdrone Assignment")
PROJ = BASE / "YOLOv8_VisDrone_Assignment_Solution"
IMAGES = BASE / "VisDrone_YOLO" / "images" / "test"
OUT = PROJ / "visual_results"
MODELS = {
    "baseline": "yolov8n.pt",
    "finetuned": str(PROJ / "runs" / "visdrone" / "yolov8n_finetuned-2" / "weights" / "best.pt"),
}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = sorted(IMAGES.glob("*.jpg"))[:5]
    if len(imgs) < 5:
        raise RuntimeError("Need at least five labelled test images.")
    for tag, weights in MODELS.items():
        model = YOLO(weights)
        for i, p in enumerate(imgs, 1):
            r = model.predict(str(p), imgsz=640, conf=0.25, device=0, verbose=False)[0]
            cv2.imwrite(str(OUT / f"{i}_{tag}.jpg"), r.plot())
    print("Saved five images per model in", OUT)

if __name__ == "__main__":
    main()
