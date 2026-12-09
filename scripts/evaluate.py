"""Evaluate the detector on the held-out clips (run ONCE, nothing is tuned here).

Usage: python scripts/evaluate.py --weights best.pt --data /content/drive/MyDrive/fourthlaw/data --out results
Distance: d = CAR_LEN * f_px / longest box side (px), f_px from the diagonal FOV and clip resolution.
GT farther than 400 m is ignored (not FN); predictions matched to it or estimated >400 m are ignored (not FP).
False alarms / min = FP * 60 / N_frames (formula from the task); FP per frame is reported too.
TTFD: GT boxes linked across frames into tracks (IoU >= 0.3); TTFD = first detected frame - track start, in video seconds.
"""
import argparse, glob, json, os
import cv2, numpy as np
from ultralytics import YOLO

CLIPS = {"eval": (2160, 3840), "eval2": (1920, 1080)}    # clip -> (W, H) of the source video
BANDS = ["0-200 m", "200-400 m"]

def xyxy(b): cx, cy, w, h = b; return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def band(d): return 0 if d < 200 else (1 if d < 400 else None)

def match(pr, gt, thr=0.5):
    """Greedy: predictions in score order take the best free GT with IoU >= thr."""
    used, hits = set(), []
    for b in pr:
        cand = [(iou(b, g), j) for j, g in enumerate(gt) if j not in used]
        v, j = max(cand, default=(0, None))
        if j is not None and v >= thr: used.add(j); hits.append(j)
        else: hits.append(None)
    return hits, used

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--data", required=True)          # frames/<clip>/*.jpg, labels_fixed/<clip>/*.txt
p.add_argument("--out", default="results")
p.add_argument("--conf", type=float, default=0.25)   # chosen on val
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--fps", type=float, default=5)       # frame sampling rate of eval clips
p.add_argument("--dfov", type=float, default=82.0)   # diagonal FOV, degrees (assumption)
p.add_argument("--car", type=float, default=4.5)     # car length, m (assumption)
a = p.parse_args()
os.makedirs(f"{a.out}/vis", exist_ok=True)
model = YOLO(a.weights)

tot = {b: dict(tp=0, fn=0, fp=0, ttfd=[], never=0) for b in (0, 1)}
per_clip, n_frames = {}, 0
for v, (W, H) in CLIPS.items():
    f_px = (np.hypot(W, H) / 2) / np.tan(np.radians(a.dfov / 2))
    dist = lambda b: a.car * f_px / max((b[2]-b[0]) * W, (b[3]-b[1]) * H)
    imgs = sorted(glob.glob(f"{a.data}/frames/{v}/*.jpg")); n_frames += len(imgs)
    c = dict(frames=len(imgs), gt=0, tp=0, fp=0)
    tracks = []                                   # dict(box, last, start, band, hit)
    for k, path in enumerate(imgs):
        r = model.predict(path, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        order = r.boxes.conf.cpu().numpy().argsort()[::-1]
        pr = [xyxy(r.boxes.xywhn.cpu().numpy()[i]) for i in order]
        lab = f"{a.data}/labels_fixed/{v}/{os.path.basename(path)[:-4]}.txt"
        gt = [xyxy(tuple(map(float, l.split()[1:]))) for l in open(lab) if l.strip()] if os.path.exists(lab) else []
        hits, used = match(pr, gt)
        c["gt"] += len(gt); c["tp"] += len(used); c["fp"] += hits.count(None)
        for b, j in zip(pr, hits):                # per band: TP by GT distance, FP by predicted distance
            bb = band(dist(gt[j])) if j is not None else band(dist(b))
            if bb is not None: tot[bb]["tp" if j is not None else "fp"] += 1
        for j, g in enumerate(gt):
            bb = band(dist(g))
            if bb is not None and j not in used: tot[bb]["fn"] += 1
        free = [t for t in tracks if t["last"] == k - 1]   # link GT into tracks
        for j, g in enumerate(gt):
            t = max(free, key=lambda t: iou(t["box"], g), default=None)
            if t is not None and iou(t["box"], g) >= 0.3: free.remove(t)
            else: t = dict(start=k, band=band(dist(g)), hit=None); tracks.append(t)
            t["box"], t["last"] = g, k
            if j in used and t["hit"] is None: t["hit"] = k
        if k in (0, len(imgs) // 2, len(imgs) - 1):    # 3 pictures per clip
            im, th = r.orig_img.copy(), max(2, W // 800)
            px = lambda b: ((int(b[0]*W), int(b[1]*H)), (int(b[2]*W), int(b[3]*H)))
            for j, g in enumerate(gt):            # GT: green = found, yellow = missed
                cv2.rectangle(im, *px(g), (0, 255, 0) if j in used else (0, 255, 255), th)
            for b, j in zip(pr, hits):            # false alarms: red
                if j is None: cv2.rectangle(im, *px(b), (0, 0, 255), th)
            cv2.imwrite(f"{a.out}/vis/{os.path.basename(path)}", im)
    for t in tracks:
        if t["band"] is None: continue
        if t["hit"] is None: tot[t["band"]]["never"] += 1
        else: tot[t["band"]]["ttfd"].append((t["hit"] - t["start"]) / a.fps)
    per_clip[v] = c
    print(f"{v}: frames {c['frames']}, GT {c['gt']}, TP {c['tp']}, FP {c['fp']}, FP per frame {c['fp']/c['frames']:.1f}, "
          f"recall {c['tp']/max(c['gt'],1):.2f}, precision {c['tp']/max(c['tp']+c['fp'],1):.2f}")

summary = {}
for b, s in tot.items():
    row = dict(gt=s["tp"] + s["fn"], detection_rate=s["tp"] / max(s["tp"] + s["fn"], 1),
               precision=s["tp"] / max(s["tp"] + s["fp"], 1),
               false_alarms_per_min=s["fp"] * 60 / n_frames,     # task formula
               fp_per_frame=s["fp"] / n_frames,
               ttfd_median_s=float(np.median(s["ttfd"])) if s["ttfd"] else None,
               tracks_found=len(s["ttfd"]), tracks_never=s["never"])
    summary[BANDS[b]] = row
    print(f"{BANDS[b]}: GT {row['gt']}, detection rate {row['detection_rate']:.2f}, precision {row['precision']:.2f}, "
          f"false alarms/min {row['false_alarms_per_min']:.1f}, FP/frame {row['fp_per_frame']:.2f}, "
          f"TTFD median {row['ttfd_median_s']}s ({row['tracks_found']} tracks found, {row['tracks_never']} never)")
json.dump(dict(bands=summary, clips=per_clip, conf=a.conf, n_frames=n_frames), open(f"{a.out}/metrics.json", "w"), indent=2)
