"""Build the YOLO dataset from final train labels.

Usage: python scripts/build_dataset.py --data /content/drive/MyDrive/fourthlaw/data --out /content/ds
- all class ids -> 0 (single class "vehicle"; CVAT exports used id 1)
- temporal split: last 20% of frames of each train clip -> val (avoids near-duplicate leakage)
- eval / eval2 are never included
"""
import argparse, glob, os, shutil

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)       # has frames/<clip>/*.jpg and labels_final/<clip>/*.txt
p.add_argument("--out", required=True)
p.add_argument("--clips", nargs="+", default=["trainA", "trainB", "trainC", "trainD"])
p.add_argument("--val-frac", type=float, default=0.2)
a = p.parse_args()

for s in ("train", "val"):
    os.makedirs(f"{a.out}/images/{s}", exist_ok=True); os.makedirs(f"{a.out}/labels/{s}", exist_ok=True)
stats = {"train": [0, 0], "val": [0, 0]}              # [images, boxes]
for clip in a.clips:
    imgs = sorted(glob.glob(f"{a.data}/frames/{clip}/*.jpg"))
    n_val = len(imgs) - int(len(imgs) * (1 - a.val_frac))   # same rounding as the training run
    for k, img in enumerate(imgs):
        s = "val" if k >= len(imgs) - n_val else "train"
        name = os.path.basename(img)[:-4]
        src = f"{a.data}/labels_final/{clip}/{name}.txt"
        rows = [l.split() for l in open(src) if l.strip()] if os.path.exists(src) else []
        open(f"{a.out}/labels/{s}/{name}.txt", "w").write("".join("0 " + " ".join(r[1:]) + "\n" for r in rows))
        shutil.copy(img, f"{a.out}/images/{s}/{name}.jpg")
        stats[s][0] += 1; stats[s][1] += len(rows)

open(f"{a.out}/data.yaml", "w").write(f"path: {a.out}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
for s, (n, b) in stats.items(): print(f"{s}: images {n}, boxes {b}")
