#!/usr/bin/env python3
"""Step 3: LiDAR-only baseline — OpenPCDet PointPillars (Project 2 checkpoint) on every subset frame.

Same preprocessing as OpenPCDet's KITTI evaluation: points are cropped to the camera field
of view (FOV_POINTS_ONLY), then the model's own point-range crop and voxelisation run.
Predictions (LiDAR frame) are converted to KITTI camera format with their projected 2D boxes.

Writes <out>/data/<id>.txt (KITTI format with score) and <out>/timing.csv:
  pre_ms    read .bin + FOV crop + voxelisation (CPU) + upload to GPU
  inf_ms    network forward incl. box decoding and NMS (GPU, synchronised)
  post_ms   conversion to KITTI camera boxes + 2D projection
  total_ms  whole frame

Needs a GPU runtime with OpenPCDet built (notebook cell 3).

python scripts/run_pointpillars.py --ckpt pointpillar.pth --root <subset>/training --frames <ids.txt> --out outputs/step3/lidar
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.boxes import fov_mask, lidar_boxes_to_objects  # noqa: E402
from fusion.kitti_io import frame_path, read_calib, read_frame_list, write_labels  # noqa: E402

IMG_SHAPE_FALLBACK = (375, 1242)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pcdet", default="/content/OpenPCDet", type=Path)
    ap.add_argument("--cfg", default="tools/cfgs/kitti_models/pointpillar.yaml")
    ap.add_argument("--score-thresh", type=float, default=None, help="override POST_PROCESSING.SCORE_THRESH")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--velodyne-dir", default=None, help="override point-cloud folder (degraded LiDAR in Step 6)")
    a = ap.parse_args()
    if not Path(a.ckpt).is_file():
        sys.exit(f"checkpoint not found: {a.ckpt!r}  (run cell 1 first; if it is on Drive, wait a few seconds after mounting)")

    import torch

    from fusion.pcdet_compat import install_stubs
    install_stubs()  # OpenPCDet imports every dataset loader; stub optional ones (e.g. av2) we never use
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    # OpenPCDet resolves _BASE_CONFIG_ relative to tools/
    here = os.getcwd()
    os.chdir(a.pcdet / "tools")
    cfg_from_yaml_file(str(a.pcdet / a.cfg), cfg)
    os.chdir(here)
    if a.score_thresh is not None:
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH = a.score_thresh
    logger = common_utils.create_logger()

    class FrameDataset(DatasetTemplate):
        def __init__(self):
            super().__init__(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
                             root_path=a.root, logger=logger)

    ds = FrameDataset()
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=a.ckpt, logger=logger, to_cpu=True)
    model.cuda().eval()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print(f"checkpoint: {Path(a.ckpt).name} | epoch {ck.get('epoch', '?')} | classes {cfg.CLASS_NAMES} | "
          f"score thresh {cfg.MODEL.POST_PROCESSING.SCORE_THRESH} | point range {cfg.DATA_CONFIG.POINT_CLOUD_RANGE}")

    (a.out / "data").mkdir(parents=True, exist_ok=True)
    frames = read_frame_list(a.frames)
    velo_path = (lambda f: Path(a.velodyne_dir) / f"{int(f):06d}.bin") if a.velodyne_dir else \
                (lambda f: frame_path(a.root, "velodyne", f))

    # image sizes vary slightly across KITTI drives; read them once from the PNG headers (no decode),
    # outside the timed loop, so LiDAR timing contains no image work
    from PIL import Image

    img_shapes = {}
    for f in frames:
        try:
            w, h = Image.open(frame_path(a.root, "image", f)).size
            img_shapes[f] = (h, w)
        except FileNotFoundError:
            img_shapes[f] = IMG_SHAPE_FALLBACK

    def run(fid: str, idx: int):
        t0 = time.perf_counter()
        pts = np.fromfile(velo_path(fid), dtype=np.float32).reshape(-1, 4)
        cal = read_calib(frame_path(a.root, "calib", fid))
        shape = img_shapes[fid]
        pts = pts[fov_mask(pts, cal, shape)]
        data = ds.prepare_data(data_dict={"points": pts, "frame_id": idx})
        batch = ds.collate_batch([data])
        load_data_to_gpu(batch)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            pred, _ = model(batch)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        p = pred[0]
        objs = lidar_boxes_to_objects(p["pred_boxes"].cpu().numpy(), p["pred_scores"].cpu().numpy(),
                                      p["pred_labels"].cpu().numpy(), cfg.CLASS_NAMES, cal, shape)
        t3 = time.perf_counter()
        return objs, len(pts), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3

    for _ in range(a.warmup):
        run(frames[0], 0)

    rows = []
    for i, fid in enumerate(frames):
        objs, npts, pre, inf, post, tot = run(fid, i)
        write_labels(a.out / "data" / f"{fid}.txt", objs)
        rows.append(dict(frame=fid, points_fov=npts, pre_ms=pre, inf_ms=inf, post_ms=post, total_ms=tot,
                         n_dets=len(objs)))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "timing.csv", index=False)
    med, p95 = df.total_ms.median(), df.total_ms.quantile(0.95)
    print(f"lidar: {len(df)} frames | total median {med:.1f} ms, p95 {p95:.1f} ms ({1000 / med:.1f} FPS) | "
          f"pre {df.pre_ms.median():.1f} / inf {df.inf_ms.median():.1f} / post {df.post_ms.median():.1f} ms | "
          f"FOV points {df.points_fov.median():.0f} | dets/frame {df.n_dets.mean():.1f}")


if __name__ == "__main__":
    main()
