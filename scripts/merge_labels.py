"""Merge auto labels into final training labels.

Usage: python scripts/merge_labels.py --yolo data/labels_c010/trainA --owl data/labels_owl/trainA \
           --manual data/labels_fixed/trainA --out data/labels_final/trainA --max-size 0.03
Rules: manually checked frames are copied as is. Other frames: all YOLO boxes + OWLv2 boxes with
score >= --owl-conf that do not overlap a YOLO box (IoU < 0.3); then drop boxes with sqrt(w*h) > --max-size.
"""
import argparse, glob, os

def load(p, min_score=0.0):
    """YOLO txt -> list of (cx, cy, w, h); a 6th column (score) is used for filtering if present."""
    if not p or not os.path.exists(p): return []
    rows = [l.split() for l in open(p) if l.strip()]
    return [tuple(map(float, r[1:5])) for r in rows if len(r) < 6 or float(r[5]) >= min_score]
def xyxy(b): return (b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2)
def iou(a, b):
    a, b = xyxy(a), xyxy(b)
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

p = argparse.ArgumentParser()
p.add_argument("--yolo", required=True)
p.add_argument("--owl", default=None)
p.add_argument("--manual", default=None)
p.add_argument("--out", required=True)
p.add_argument("--owl-conf", type=float, default=0.25)   # chosen on manual train frames, not on eval
p.add_argument("--max-size", type=float, default=1.0)    # sqrt of normalized box area
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
n = dict(manual=0, auto=0, yolo=0, owl=0, dropped=0)
for f in sorted(glob.glob(f"{a.yolo}/*.txt")):
    name = os.path.basename(f)
    man = f"{a.manual}/{name}" if a.manual else None
    if man and os.path.exists(man):
        boxes = load(man); n["manual"] += 1
    else:
        yolo = load(f)
        owl = [b for b in load(f"{a.owl}/{name}" if a.owl else None, a.owl_conf) if all(iou(b, y) < 0.3 for y in yolo)]
        boxes = [b for b in yolo + owl if (b[2] * b[3]) ** 0.5 <= a.max_size]
        n["auto"] += 1; n["yolo"] += len(yolo); n["owl"] += len(owl); n["dropped"] += len(yolo) + len(owl) - len(boxes)
    open(f"{a.out}/{name}", "w").write("".join(f"0 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n" for b in boxes))
print(f"manual frames {n['manual']}, auto frames {n['auto']}: YOLO {n['yolo']} + OWLv2 {n['owl']}, dropped by size {n['dropped']}")
