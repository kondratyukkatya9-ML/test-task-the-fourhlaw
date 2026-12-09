"""Train the tiny single-class vehicle detector from scratch.

Usage: python scripts/train.py --data /content/ds/data.yaml --project runs
Checkpoint selection uses the val split only (best.pt = best val mAP). Eval clips are never used here.
"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--cfg", default="configs/yolo11t_w075.yaml")   # 434,183 params
p.add_argument("--data", required=True)                         # data.yaml with train/val
p.add_argument("--imgsz", type=int, default=1280)               # small cars: keep resolution high
p.add_argument("--epochs", type=int, default=150)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--project", default="runs")
p.add_argument("--name", default="tiny_w075")
a = p.parse_args()

model = YOLO(a.cfg)
print("params:", sum(t.numel() for t in model.model.parameters()))
model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
            pretrained=False,      # COCO weights do not fit this width -> random init
            patience=40, cache="ram", workers=4, seed=0,
            project=a.project, name=a.name, exist_ok=True)
