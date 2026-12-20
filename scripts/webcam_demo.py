import os, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
import cv2
from ultralytics import YOLO

WEIGHTS = Path(r"C:\Users\pc\Desktop\Visdrone Assignment\YOLOv8_VisDrone_Assignment_Solution\runs\visdrone\yolov8n_finetuned-2\weights\best.pt")
model = YOLO(str(WEIGHTS))
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam unavailable")
last = time.perf_counter()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, imgsz=640, conf=0.25, device=0, verbose=False)[0]
    view = result.plot()
    now = time.perf_counter()
    fps = 1 / max(now - last, 1e-9)
    last = now
    cv2.putText(view, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("VisDrone YOLOv8 - press q to quit", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
