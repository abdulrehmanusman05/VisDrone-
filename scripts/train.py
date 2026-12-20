import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(r"C:\Users\pc\Desktop\Visdrone Assignment")
PROJ_DIR = ROOT / "YOLOv8_VisDrone_Assignment_Solution"
DATA_YAML = ROOT / "VisDrone_YOLO" / "visdrone.yaml"

def main():
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        optimizer="AdamW",
        lr0=0.001,
        seed=42,
        patience=15,
        amp=True,
        plots=True,
        project=str(PROJ_DIR / "runs" / "visdrone"),
        name="yolov8n_finetuned",
        pretrained=True,
        close_mosaic=10,
    )
    best = PROJ_DIR / "runs" / "visdrone" / "yolov8n_finetuned" / "weights" / "best.pt"
    print("Best weights:", best)

if __name__ == "__main__":
    main()
