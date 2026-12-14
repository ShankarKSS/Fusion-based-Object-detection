#!/usr/bin/env python3
"""Side-by-side detections on the same frames: GT, then one panel per method.

Colour code in method panels:  class colour = correct (2D IoU >= 0.5 with a GT of that class),
red = false positive, thin yellow = missed GT (moderate-visible objects only).
3D detections are drawn as projected 3D boxes, 2D-only detections as rectangles.

python scripts/visualize_dets.py --root <subset>/training --frames <ids.txt> --num 6 \
    --method camera=outputs/step3/camera --method lidar=outputs/step3/lidar --out outputs/step3/vis
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.boxes import iou2d_matrix  # noqa: E402
from fusion.evaluation import CLASS_CFG  # noqa: E402
from fusion.kitti_io import frame_path, load_image, load_labels, read_calib, read_frame_list  # noqa: E402
from fusion.viz import CLASS_COLORS, draw_box2d, draw_box3d, put_label, title_bar  # noqa: E402

RED, YELLOW = (40, 40, 255), (0, 230, 255)


def visible(g) -> bool:
    return g.type in CLASS_CFG and (g.bbox[3] - g.bbox[1]) >= 25 and g.occlusion <= 1 and g.truncation <= 0.3


def panel(img, cal, gts, dets, name, score, with_title: bool = True):
    p = img.copy()
    dets = sorted([d for d in dets if d.type in CLASS_CFG and d.score >= score], key=lambda d: -d.score)
    g_box = np.array([g.bbox for g in gts]).reshape(-1, 4)
    iou = iou2d_matrix(np.array([d.bbox for d in dets]).reshape(-1, 4), g_box)
    used = np.zeros(len(gts), bool)
    n_tp = n_fp = 0
    for i, d in enumerate(dets):
        ok = [j for j in np.argsort(-iou[i]) if iou[i, j] >= 0.5 and not used[j]
              and (gts[j].type == d.type or gts[j].type in CLASS_CFG[d.type][1])]
        if ok:
            used[ok[0]] = True
            col, n_tp = CLASS_COLORS.get(d.type, (255, 255, 255)), n_tp + 1
        else:
            col, n_fp = RED, n_fp + 1
        if d.has_3d:
            draw_box3d(p, d, cal, color=col, thickness=2)
        else:
            draw_box2d(p, d.bbox, col, 2)
        put_label(p, f"{d.type[:3]} {d.score:.2f}", (int(d.bbox[0]), max(int(d.bbox[1]) - 3, 12)), col)
    n_miss = 0
    for j, g in enumerate(gts):
        if not used[j] and visible(g):
            draw_box2d(p, g.bbox, YELLOW, 1)
            n_miss += 1
    title = f"{name}: score >= {score}  |  correct {n_tp}  false pos {n_fp}  missed {n_miss}"
    return title_bar(p, title) if with_title else (p, title)


def gt_panel(img, cal, gts, fid, with_title: bool = True):
    g = img.copy()
    for o in gts:
        col = CLASS_COLORS.get(o.type, (200, 200, 200))
        draw_box3d(g, o, cal, color=col, thickness=2)
        put_label(g, f"{o.type[:3]} {o.distance:.0f}m", (int(o.bbox[0]), max(int(o.bbox[1]) - 3, 12)), col)
    title = f"{fid}  ground truth (3D boxes, distance)"
    return title_bar(g, title) if with_title else (g, title)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--method", action="append", required=True, help="name=folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--score", type=float, default=0.3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    frames = read_frame_list(a.frames)
    ids = [f"{int(i):06d}" for i in a.ids] if a.ids else \
        [frames[i] for i in np.linspace(0, len(frames) - 1, min(a.num, len(frames))).astype(int)]
    methods = [s.split("=", 1) for s in a.method]

    for fid in ids:
        img = load_image(frame_path(a.root, "image", fid))
        cal = read_calib(frame_path(a.root, "calib", fid))
        gts = [g for g in load_labels(frame_path(a.root, "label", fid)) if g.type != "DontCare"]
        rows = [gt_panel(img, cal, gts, fid)]
        for name, folder in methods:
            dets = load_labels(Path(folder) / "data" / f"{fid}.txt")
            rows.append(panel(img, cal, gts, dets, name, a.score))
        out = a.out / f"dets_{fid}.png"
        cv2.imwrite(str(out), np.vstack(rows))
        print("wrote", out)


if __name__ == "__main__":
    main()
