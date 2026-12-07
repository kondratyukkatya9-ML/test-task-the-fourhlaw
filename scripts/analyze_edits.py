import argparse, glob, os
import numpy as np

def load(path):
    if not os.path.exists(path):
        return []
    return [tuple(map(float, l.split()[1:])) for l in open(path) if l.strip()]

def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-9)

p = argparse.ArgumentParser()
p.add_argument("auto_dir")
p.add_argument("fixed_dir")
p.add_argument("--n", type=int, default=35)
a = p.parse_args()

rows = {"kept": [], "removed": [], "added": []}
files = sorted(glob.glob(os.path.join(a.fixed_dir, "*.txt")))[:a.n]
for f in files:
    name = os.path.basename(f)
    auto, fix = load(os.path.join(a.auto_dir, name)), load(f)
    used = set()
    for fb in fix:
        best, bi = 0, -1
        for i, ab in enumerate(auto):
            if i not in used and iou(fb, ab) > best:
                best, bi = iou(fb, ab), i
        if best >= 0.5:
            used.add(bi)
            rows["kept"].append(auto[bi])
        else:
            rows["added"].append(fb)
    rows["removed"] += [ab for i, ab in enumerate(auto) if i not in used]

print(f"кадрів: {len(files)}")
for k, bs in rows.items():
    if not bs:
        print(k, 0); continue
    b = np.array(bs)
    size = np.sqrt(b[:, 2] * b[:, 3])
    ratio = np.maximum(b[:, 2], b[:, 3]) / np.minimum(b[:, 2], b[:, 3])
    print(f"\n{k}: {len(b)} боксів")
    print(f"  розмір  min {size.min():.4f}  медіана {np.median(size):.4f}  max {size.max():.4f}")
    print(f"  форма   медіана {np.median(ratio):.2f}  max {ratio.max():.2f}")
    for i in range(3):
        m = (b[:, 1] >= i/3) & (b[:, 1] < (i+1)/3)
        if m.any():
            print(f"  третина {i} (0=верх): {m.sum()} шт, медіана розміру {np.median(size[m]):.4f}")