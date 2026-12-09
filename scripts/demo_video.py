"""Render a demo video: detector boxes drawn on every frame of a clip (no metrics).

Usage: python scripts/demo_video.py --weights best.pt --video eval.mp4 --out results/demo_eval.mp4
"""
import argparse, os, subprocess
import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--video", required=True)
p.add_argument("--out", required=True)
p.add_argument("--conf", type=float, default=0.25)    # same threshold as evaluation (chosen on val)
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--max-side", type=int, default=1280)  # output size, keeps the file small
a = p.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
s = a.max_side / max(W, H); w, h = int(W * s) // 2 * 2, int(H * s) // 2 * 2
tmp = a.out + ".tmp.mp4"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
n = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
    small = cv2.resize(frame, (w, h))
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy() * s, r.boxes.conf.cpu().numpy()):
        cv2.rectangle(small, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(small, f"{c:.2f}", (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    vw.write(small); n += 1
cap.release(); vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-crf", "28",
                "-pix_fmt", "yuv420p", a.out], check=True)   # H.264 so browsers/GitHub can play it
os.remove(tmp)
print(f"{n} frames, {fps:.1f} fps, {w}x{h} -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
