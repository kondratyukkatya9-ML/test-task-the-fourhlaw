import argparse, glob, os, shutil
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("in_dir")
p.add_argument("out_dir")
p.add_argument("--edges", type=float, nargs=4, required=True)  # межі смуг по y
p.add_argument("--th", type=float, nargs=3, required=True)     # макс. розмір у кожній смузі
a = p.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
total = removed = 0
for f in sorted(glob.glob(os.path.join(a.in_dir, "*.txt"))):
    keep = []
    for line in open(f):
        if not line.strip():
            continue
        _, cx, cy, w, h = map(float, line.split())
        band = int(np.clip(np.searchsorted(a.edges, cy) - 1, 0, 2))
        total += 1
        if np.sqrt(w * h) > a.th[band]:
            removed += 1
        else:
            keep.append(line.strip())
    open(os.path.join(a.out_dir, os.path.basename(f)), "w").write("\n".join(keep) + ("\n" if keep else ""))

print(f"боксів {total}, прибрано {removed} ({removed/total:.0%})")
