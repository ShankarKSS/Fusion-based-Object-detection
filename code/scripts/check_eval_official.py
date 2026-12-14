#!/usr/bin/env python3
"""Debug/validation (separate file): compare our evaluator with OpenPCDet's official KITTI eval.

Runs pcdet's kitti_object_eval_python on the same predictions and prints its Car/Pedestrian/Cyclist
AP|R40 (bbox, bev, 3d at moderate) next to ours. Small differences (< ~1 AP) are expected from
greedy matching; large ones mean a bug in format or conversion. Needs the GPU runtime (pcdet's
rotated IoU uses numba.cuda).

python scripts/check_eval_official.py --gt-root <subset>/training --frames <ids.txt> --det outputs/step3/lidar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.evaluation import evaluate  # noqa: E402
from fusion.kitti_io import read_frame_list  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gt-root", required=True, type=Path)
ap.add_argument("--frames", required=True, type=Path)
ap.add_argument("--det", required=True, type=Path, help="method folder containing data/")
a = ap.parse_args()

import warnings  # noqa: E402

from fusion.pcdet_compat import install_stubs  # noqa: E402

warnings.filterwarnings("ignore", message=".*Grid size.*")        # numba: small kernels on a T4, harmless
warnings.filterwarnings("ignore", category=SyntaxWarning)

install_stubs()  # OpenPCDet imports every dataset loader; stub optional ones (e.g. av2) we never use
from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval  # noqa: E402
from pcdet.datasets.kitti.kitti_object_eval_python import kitti_common as kc  # noqa: E402

frames = read_frame_list(a.frames)
ids = [int(f) for f in frames]
gt = kc.get_label_annos(str(a.gt_root / "label_2"), ids)
dt = kc.get_label_annos(str(a.det / "data"), ids)
txt, d = kitti_eval.get_official_eval_result(gt, dt, ["Car", "Pedestrian", "Cyclist"])
# result keys look like "Car_3d/moderate_R40", "Car_bev/moderate_R40", "Car_image/moderate_R40"
official = {}
for k, v in d.items():
    if k.endswith("/moderate_R40"):
        cls, met = k.split("/")[0].rsplit("_", 1)
        official[(cls, {"image": "bbox"}.get(met, met))] = float(v)

ours = evaluate(frames, a.gt_root, a.det / "data", metrics=("bbox", "bev", "3d"), bands=("all",))
print(f"\n{'class':<12}{'metric':<7}{'official':>10}{'ours':>9}{'diff':>8}")
for r in ours.itertuples():
    o = official.get((str(r.cls), r.metric))
    diff = f"{r.AP - o:+8.2f}" if o is not None else "     n/a"
    print(f"{str(r.cls):<12}{r.metric:<7}{(f'{o:10.2f}' if o is not None else '       n/a')}{r.AP:9.2f}{diff}")
if not official:
    print("\n(no moderate_R40 keys found; official result keys were:)", sorted(d)[:12])
