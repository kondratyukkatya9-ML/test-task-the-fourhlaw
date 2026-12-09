"""mAP@0.5 on the eval clips, per distance band and overall (bonus metric; nothing is tuned on it).

Usage: python scripts/map50.py --weights best.pt --data /content/drive/MyDrive/fourthlaw/data
Same distance rules as evaluate.py: GT > 400 m and predictions matched to it or estimated > 400 m are ignored.
"""
import argparse, glob, os
import numpy as np
from ultralytics import YOLO

CLIPS = {"eval": (2160, 3840), "eval2": (1920, 1080)}
def xyxy(b): cx, cy, w, h = b; return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def band(d): return 0 if d < 200 else (1 if d < 400 else None)

def ap(scores, tps, n_pos):
    """All-point interpolated average precision (area under the precision-recall curve)."""
    if n_pos == 0: return float("nan")
    o = np.argsort(-np.array(scores)); tp = np.array(tps, float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_pos, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--data", required=True)
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--dfov", type=float, default=82.0)
p.add_argument("--car", type=float, default=4.5)
a = p.parse_args()
model = YOLO(a.weights)

S = {b: ([], [], 0) for b in (0, 1)}       # band -> (scores, is_tp, n_gt)
S = {b: {"s": [], "tp": [], "n": 0} for b in (0, 1)}
for v, (W, H) in CLIPS.items():
    f_px = (np.hypot(W, H) / 2) / np.tan(np.radians(a.dfov / 2))
    dist = lambda b: a.car * f_px / max((b[2]-b[0]) * W, (b[3]-b[1]) * H)
    for path in sorted(glob.glob(f"{a.data}/frames/{v}/*.jpg")):
        r = model.predict(path, imgsz=a.imgsz, conf=0.001, verbose=False)[0]
        sc = r.boxes.conf.cpu().numpy(); bx = r.boxes.xywhn.cpu().numpy()
        lab = f"{a.data}/labels_fixed/{v}/{os.path.basename(path)[:-4]}.txt"
        gt = [xyxy(tuple(map(float, l.split()[1:]))) for l in open(lab) if l.strip()] if os.path.exists(lab) else []
        gb = [band(dist(g)) for g in gt]
        for b in gb:
            if b is not None: S[b]["n"] += 1
        used = set()
        for i in np.argsort(-sc):                  # greedy matching in score order, IoU >= 0.5
            pb = xyxy(bx[i])
            v_, j = max([(iou(pb, g), j) for j, g in enumerate(gt) if j not in used], default=(0, None))
            if j is not None and v_ >= 0.5:
                used.add(j); b, hit = gb[j], 1
            else:
                b, hit = band(dist(pb)), 0
            if b is not None: S[b]["s"].append(float(sc[i])); S[b]["tp"].append(hit)

names = ["0-200 m", "200-400 m"]
for b in (0, 1): print(f"mAP@0.5 {names[b]}: {ap(S[b]['s'], S[b]['tp'], S[b]['n']):.3f}  (GT {S[b]['n']})")
allS = S[0]["s"] + S[1]["s"]; allT = S[0]["tp"] + S[1]["tp"]
print(f"mAP@0.5 both bands: {ap(allS, allT, S[0]['n'] + S[1]['n']):.3f}")
