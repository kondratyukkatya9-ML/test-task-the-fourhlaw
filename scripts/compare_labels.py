import argparse, glob, os

def load(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path).read().split("\n"):
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            out.append((cx - w/2, cy - h/2, cx + w/2, cy + h/2))
    return out

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0

p = argparse.ArgumentParser()
p.add_argument("auto_dir")    # автомітки
p.add_argument("fixed_dir")   # виправлені в CVAT
a = p.parse_args()

added = removed = fixed = same = 0
for fpath in sorted(glob.glob(os.path.join(a.fixed_dir, "*.txt"))):
    name = os.path.basename(fpath)
    auto, fix = load(os.path.join(a.auto_dir, name)), load(fpath)
    used = set()
    for fb in fix:
        best, bi = 0, -1
        for i, ab in enumerate(auto):
            if i not in used and iou(fb, ab) > best:
                best, bi = iou(fb, ab), i
        if best >= 0.5:
            used.add(bi)
            if best >= 0.9: same += 1
            else: fixed += 1
        else:
            added += 1
    removed += len(auto) - len(used)

print(f"unchanged {same}, fixed {fixed}, added {added}, removed {removed}")