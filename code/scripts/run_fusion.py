#!/usr/bin/env python3
"""Step 4: late fusion of the Step 3 camera and LiDAR detections (CPU, a few seconds).

Writes <out>/fused3d/{data,timing.csv} and <out>/fused2d/{data,timing.csv} and <out>/config.json.
timing.csv: fuse_ms = association + scoring; total_ms = camera + LiDAR + fusion, i.e. the two
detectors run one after the other on one GPU (sequential worst case); parallel_ms = max of the
two detectors + fusion (if each sensor had its own pipeline).

python scripts/run_fusion.py --camera outputs/step3/camera --lidar outputs/step3/lidar \
    --frames <ids.txt> --out outputs/step4
Options to change the rule (used in Step 6): --score avg|max|noisy_or  --keep matched|all
    --iou-car 0.5 --iou-ped 0.3 --iou-cyc 0.4 --lidar-unmatched 0.5 --camera-unmatched 0.6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.kitti_io import load_labels, read_frame_list, write_labels  # noqa: E402
from fusion.late_fusion import FusionCfg, fuse_frame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, type=Path)
    ap.add_argument("--lidar", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--score", default="noisy_or", choices=["noisy_or", "avg", "max", "lidar", "camera"])
    ap.add_argument("--keep", default="all", choices=["all", "matched"])
    ap.add_argument("--iou-car", type=float, default=0.5)
    ap.add_argument("--iou-ped", type=float, default=0.3)
    ap.add_argument("--iou-cyc", type=float, default=0.4)
    ap.add_argument("--lidar-unmatched", type=float, default=0.5)
    ap.add_argument("--camera-unmatched", type=float, default=0.6)
    ap.add_argument("--cam-min-score", type=float, default=0.05)
    a = ap.parse_args()

    cfg = FusionCfg(iou={"Car": a.iou_car, "Pedestrian": a.iou_ped, "Cyclist": a.iou_cyc}, score=a.score,
                    keep=a.keep, lidar_unmatched=a.lidar_unmatched, camera_unmatched=a.camera_unmatched,
                    cam_min_score=a.cam_min_score)
    for sub in ("fused3d", "fused2d"):
        (a.out / sub / "data").mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    frames = read_frame_list(a.frames)
    cam_t = pd.read_csv(a.camera / "timing.csv", dtype={"frame": str}).set_index("frame")
    lid_t = pd.read_csv(a.lidar / "timing.csv", dtype={"frame": str}).set_index("frame")

    rows, stats = [], []
    for fid in frames:
        cam = load_labels(a.camera / "data" / f"{fid}.txt")
        lid = load_labels(a.lidar / "data" / f"{fid}.txt")
        t0 = time.perf_counter()
        f3, f2, info = fuse_frame(lid, cam, cfg)
        fuse_ms = (time.perf_counter() - t0) * 1e3
        write_labels(a.out / "fused3d" / "data" / f"{fid}.txt", f3)
        write_labels(a.out / "fused2d" / "data" / f"{fid}.txt", f2)
        k = fid if fid in cam_t.index else str(int(fid))
        c_ms, l_ms = float(cam_t.loc[k, "total_ms"]), float(lid_t.loc[k, "total_ms"])
        rows.append(dict(frame=fid, camera_ms=c_ms, lidar_ms=l_ms, fuse_ms=fuse_ms,
                         total_ms=c_ms + l_ms + fuse_ms, parallel_ms=max(c_ms, l_ms) + fuse_ms))
        stats.append(info)

    t = pd.DataFrame(rows)
    for sub in ("fused3d", "fused2d"):
        t.to_csv(a.out / sub / "timing.csv", index=False)
    s = pd.DataFrame(stats)
    print(f"fused {len(frames)} frames | rule: score={cfg.score}, keep={cfg.keep}, IoU {cfg.iou}, "
          f"unmatched x{cfg.lidar_unmatched} (LiDAR) / x{cfg.camera_unmatched} (camera)")
    print(f"per frame: {s.n_lidar.mean():.1f} LiDAR boxes, {s.n_matched.mean():.1f} matched to a camera box "
          f"({100 * s.n_matched.sum() / max(1, s.n_lidar.sum()):.0f}%)")
    print(f"runtime: fusion median {t.fuse_ms.median():.2f} ms | camera+LiDAR+fusion sequential "
          f"{t.total_ms.median():.1f} ms ({1000 / t.total_ms.median():.1f} FPS), parallel {t.parallel_ms.median():.1f} ms")


if __name__ == "__main__":
    main()
