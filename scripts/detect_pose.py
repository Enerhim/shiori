"""Run with ComfyUI's venv python (it has torch + ultralytics).

usage: detect_pose.py OUT.json IMG...
Writes {image_path: [[x_norm, y_norm, conf] * 17]} using YOLO pose (COCO-17), best person per image.
"""

import json
import sys

from ultralytics import YOLO

out_path, images = sys.argv[1], sys.argv[2:]
model = YOLO("yolo11m-pose.pt")
result = {}
for path in images:
    r = model(path, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        continue
    # Largest detected person.
    boxes = r.boxes.xywh.cpu().numpy()
    best = int((boxes[:, 2] * boxes[:, 3]).argmax())
    xyn = r.keypoints.xyn[best].cpu().numpy()
    conf = r.keypoints.conf[best].cpu().numpy() if r.keypoints.conf is not None else [1.0] * 17
    result[path] = [[float(x), float(y), float(c)] for (x, y), c in zip(xyn, conf, strict=True)]
with open(out_path, "w") as stream:
    json.dump(result, stream)
