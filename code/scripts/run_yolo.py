#!/usr/bin/env python3
"""Step 3: camera-only baseline — YOLO (Project 1 weights) on every subset frame.

Writes <out>/data/<id>.txt in KITTI format (2D boxes, dummy 3D fields, score) and
<out>/timing.csv with per-frame milliseconds:
  read_ms   image file read (cv2)
  pre_ms    Ultralytics preprocess (letterbox, normalise, upload)
  inf_ms    network forward pass
  post_ms   NMS + box rescale
  total_ms  wall time for the whole frame (read -> detections in memory)

python scripts/run_yolo.py --weights best.pt --root <subset>/training --frames <ids.txt> --out outputs/step3/camera
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.kitti_io import Object3D, frame_path, read_frame_list, write_labels  # noqa: E402

# Ultralytics kitti.yaml class names -> KITTI label names
NAME_MAP = {"car": "Car", "van": "Van", "truck": "Truck", "pedestrian": "Pedestrian",
            "person_sitting": "Person_sitting", "cyclist": "Cyclist", "tram": "Tram", "misc": "Misc"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.01, help="low threshold so AP sees the full PR curve")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    ap.add_argument("--device", default="0")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--image-dir", default=None, help="override image folder (degraded images in Step 6)")
    a = ap.parse_args()

    from ultralytics import YOLO

    (a.out / "data").mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    names = model.names
    frames = read_frame_list(a.frames)
    img_path = (lambda f: Path(a.image_dir) / f"{int(f):06d}.png") if a.image_dir else \
               (lambda f: frame_path(a.root, "image", f))
    dev = a.device if a.device == "cpu" else int(a.device)

    warm = cv2.imread(str(img_path(frames[0])))
    for _ in range(a.warmup):
        model.predict(warm, imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=dev, verbose=False)

    rows = []
    for i, fid in enumerate(frames):
        t0 = time.perf_counter()
        img = cv2.imread(str(img_path(fid)))
        t1 = time.perf_counter()
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=dev, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        t2 = time.perf_counter()

        objs = [Object3D(type=NAME_MAP.get(names[c], str(names[c]).capitalize()), truncation=-1.0, occlusion=-1,
                         alpha=-10.0, bbox=b.astype(np.float64), h=-1, w=-1, l=-1,
                         loc=np.array([-1000.0, -1000.0, -1000.0]), ry=-10.0, score=float(s))
                for b, s, c in zip(boxes, scores, cls)]
        write_labels(a.out / "data" / f"{fid}.txt", objs)
        sp = r.speed
        rows.append(dict(frame=fid, read_ms=(t1 - t0) * 1e3, pre_ms=sp["preprocess"], inf_ms=sp["inference"],
                         post_ms=sp["postprocess"], total_ms=(t2 - t0) * 1e3, n_dets=len(objs)))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "timing.csv", index=False)
    med, p95 = df.total_ms.median(), df.total_ms.quantile(0.95)
    print(f"camera: {len(df)} frames | total median {med:.1f} ms, p95 {p95:.1f} ms ({1000 / med:.1f} FPS) | "
          f"read {df.read_ms.median():.1f} / pre {df.pre_ms.median():.1f} / inf {df.inf_ms.median():.1f} / "
          f"post {df.post_ms.median():.1f} ms | dets/frame {df.n_dets.mean():.1f} (conf >= {a.conf})")


if __name__ == "__main__":
    main()
