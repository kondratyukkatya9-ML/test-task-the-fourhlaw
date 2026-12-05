import argparse, glob, os
import cv2

p = argparse.ArgumentParser()
p.add_argument("frames_dir")
p.add_argument("labels_dir")
p.add_argument("out_dir")
p.add_argument("--every", type=int, default=10)  # малювати кожен N-й кадр
a = p.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
images = sorted(glob.glob(os.path.join(a.frames_dir, "*.jpg")))[::a.every]
for path in images:
    img = cv2.imread(path)
    h, w = img.shape[:2]
    name = os.path.splitext(os.path.basename(path))[0]
    lbl = os.path.join(a.labels_dir, name + ".txt")
    n = 0
    if os.path.exists(lbl):
        for line in open(lbl).read().split("\n"):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            n += 1
    cv2.putText(img, f"{name}: {n} boxes", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(a.out_dir, name + ".jpg"), img)
print(f"saved {len(images)} images to {a.out_dir}")
