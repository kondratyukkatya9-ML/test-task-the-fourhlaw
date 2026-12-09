"""Open-vocabulary auto-labelling with OWLv2 on tiles (finds small cars seen from above).

Usage: python scripts/owl_label.py --frames data/frames/trainA --out data/labels_owl/trainA [--only data/labels_fixed/trainA]
Output: YOLO txt per frame, with the score as a 6th column: "0 cx cy w h score".
The score threshold used for final labels (0.25) is applied later in merge_labels.py.
"""
import argparse, glob, os
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import Owlv2Processor, Owlv2ForObjectDetection

p = argparse.ArgumentParser()
p.add_argument("--frames", required=True)
p.add_argument("--out", required=True)
p.add_argument("--only", default=None)          # optional: label only frames that have a txt in this folder
p.add_argument("--tile", type=int, default=960)
p.add_argument("--overlap", type=int, default=160)
p.add_argument("--conf", type=float, default=0.15)   # low on purpose; final threshold is applied when merging
p.add_argument("--max-size", type=float, default=0.05)  # drop huge boxes (w or h > 5% of the frame)
p.add_argument("--limit", type=int, default=None)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "google/owlv2-base-patch16-ensemble"
proc = Owlv2Processor.from_pretrained(MODEL_ID)
model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(dev).eval()
prompts = [["a car seen from above", "a truck seen from above", "a car"]]

def postprocess(o, s):
    """OWLv2 pads each tile to a square, so target size is the longer side. Works with old and new transformers."""
    ts = torch.tensor([[s, s]])
    if hasattr(proc, "post_process_grounded_object_detection"):
        return proc.post_process_grounded_object_detection(outputs=o, threshold=a.conf, target_sizes=ts)[0]
    return proc.image_processor.post_process_object_detection(o, threshold=a.conf, target_sizes=ts)[0]

names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{a.frames}/*.jpg"))
if a.only: names = [n for n in names if os.path.exists(f"{a.only}/{n}.txt")]
os.makedirs(a.out, exist_ok=True)
for name in names[:a.limit]:
    img = Image.open(f"{a.frames}/{name}.jpg").convert("RGB"); W, H = img.size
    boxes, scores = [], []
    step = a.tile - a.overlap
    for y in range(0, H, step):
        for x in range(0, W, step):
            tile = img.crop((x, y, min(x + a.tile, W), min(y + a.tile, H)))
            inp = proc(text=prompts, images=tile, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = model(**inp)
            r = postprocess(o, max(tile.size))
            for b, sc in zip(r["boxes"].cpu(), r["scores"].cpu()):
                boxes.append([b[0] + x, b[1] + y, b[2] + x, b[3] + y]); scores.append(float(sc))  # tile -> frame coords
    lines = []
    if boxes:
        B, S = torch.tensor(boxes), torch.tensor(scores)
        for i in nms(B, S, 0.5).tolist():          # merge duplicates from overlapping tiles
            x1, y1, x2, y2 = B[i].tolist(); w, h = (x2 - x1) / W, (y2 - y1) / H
            if w < a.max_size and h < a.max_size:
                lines.append(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {w:.6f} {h:.6f} {S[i]:.4f}")
    open(f"{a.out}/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
    print(name, len(lines))
