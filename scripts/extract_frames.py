import argparse, cv2, os

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("out_dir")
p.add_argument("--fps", type=float, default=1.0)  # скільки кадрів на секунду зберігати
a = p.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
cap = cv2.VideoCapture(a.video)
src_fps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, round(src_fps / a.fps))
name = os.path.splitext(os.path.basename(a.video))[0]
i = saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        cv2.imwrite(f"{a.out_dir}/{name}_{i:06d}.jpg", frame)
        saved += 1
    i += 1
print(f"{name}: {src_fps:.1f} fps, {i} frames, saved {saved}")