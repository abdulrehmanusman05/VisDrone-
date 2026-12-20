from pathlib import Path
import os, yaml, cv2

BASE = Path(r"C:\Users\pc\Desktop\Visdrone Assignment")
OUT = BASE / "VisDrone_YOLO"
SPLITS = {
    "train": BASE / "VisDrone2019-DET-train" / "VisDrone2019-DET-train",
    "val":   BASE / "VisDrone2019-DET-val"   / "VisDrone2019-DET-val",
    "test":  BASE / "VisDrone2019-DET-test-dev" / "VisDrone2019-DET-test-dev",
}
NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

def link_or_copy(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        os.link(src, dst)

def convert(split: str, src: Path):
    ann_dir = src / "annotations"
    img_dir = src / "images"
    if not ann_dir.exists() or not img_dir.exists():
        raise FileNotFoundError(f"Missing images/annotations under {src}")
    out_i, out_l = OUT / "images" / split, OUT / "labels" / split
    out_i.mkdir(parents=True, exist_ok=True)
    out_l.mkdir(parents=True, exist_ok=True)
    n = 0
    for ip in sorted(img_dir.glob("*.jpg")):
        ap = ann_dir / f"{ip.stem}.txt"
        if not ap.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        labels = []
        for line in ap.read_text(encoding="utf-8", errors="ignore").splitlines():
            v = line.strip().split(",")
            if len(v) < 8:
                continue
            x, y, bw, bh = map(float, v[:4])
            cls = int(float(v[5]))
            if not 1 <= cls <= 10 or bw <= 0 or bh <= 0:
                continue
            cx, cy = (x + bw / 2.0) / w, (y + bh / 2.0) / h
            nw, nh = min(1.0, max(0.0, bw / w)), min(1.0, max(0.0, bh / h))
            cx, cy = min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy))
            labels.append(f"{cls - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        link_or_copy(ip, out_i / ip.name)
        (out_l / f"{ip.stem}.txt").write_text("\n".join(labels), encoding="utf-8")
        n += 1
    print(f"{split} images converted: {n}")

def main():
    for split, src in SPLITS.items():
        convert(split, src)
    data = {
        "path": str(OUT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(NAMES)},
    }
    yaml_path = OUT / "visdrone.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print("Created", yaml_path)

if __name__ == "__main__":
    main()
