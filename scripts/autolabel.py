import argparse, csv, glob, os
import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# COCO id -> наш клас vehicle (0)
VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

p = argparse.ArgumentParser()
p.add_argument("frames_dir")            # папка з кадрами
p.add_argument("labels_dir")            # куди писати мітки YOLO
p.add_argument("--model", default="yolo11x.pt")
p.add_argument("--conf", type=float, default=0.25)
p.add_argument("--slice", type=int, default=640)
a = p.parse_args()

os.makedirs(a.labels_dir, exist_ok=True)
model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics", model_path=a.model,
    confidence_threshold=a.conf, device="cuda:0")

log = open(os.path.join(a.labels_dir, "_scores.csv"), "w", newline="")
w = csv.writer(log)
w.writerow(["image", "class", "score", "x1", "y1", "x2", "y2"])

images = sorted(glob.glob(os.path.join(a.frames_dir, "*.jpg")))
total = 0
for path in images:
    h, wid = cv2.imread(path).shape[:2]
    res = get_sliced_prediction(
        path, model, slice_height=a.slice, slice_width=a.slice,
        overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
    lines = []
    for o in res.object_prediction_list:
        if o.category.id not in VEHICLE_IDS:
            continue
        x1, y1, x2, y2 = o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy
        cx, cy = (x1 + x2) / 2 / wid, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / wid, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        w.writerow([os.path.basename(path), VEHICLE_IDS[o.category.id],
                    round(o.score.value, 3), int(x1), int(y1), int(x2), int(y2)])
    name = os.path.splitext(os.path.basename(path))[0]
    with open(os.path.join(a.labels_dir, name + ".txt"), "w") as f:
        f.write("\n".join(lines))
    total += len(lines)
log.close()
print(f"{a.frames_dir}: {len(images)} images, {total} boxes")