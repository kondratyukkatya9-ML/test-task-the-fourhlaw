# Aerial vehicle detection (drone footage)

Tiny (< 500k params) single-class `vehicle` detector trained on frames from Pexels drone clips,
with auto-labeling, manual label QA and per-distance evaluation (0–200 m, 200–400 m).

## Data
_Clips used (train: 8968356, 5382494, 8457857, 3405804; eval: 32179597), frame sampling rate, split, counts per distance band._

## Labels
_Auto-labeling model and settings, review process, counts of boxes added / removed / fixed._

## Training
_Architecture and how it was shrunk below 500k params, hyperparameters, how checkpoint and threshold were chosen without touching the eval clip._

## Eval setup
_Distance estimation from box size (car length, camera FOV, assumptions), metrics: detection rate, precision, false alarms/min, time to first detection, mAP@0.5._

## Results
| Band | Detection rate | Precision | False alarms / min | Time to first detection | mAP@0.5 |
|------|----------------|-----------|--------------------|-------------------------|---------|
| 0–200 m | | | | | |
| 200–400 m | | | | | |

_Example eval frames (prediction vs ground truth), demo video, weights link._

## What next
_What I would do with more time._

## Use of AI tools
_Disclosure of AI assistance used in this task._
