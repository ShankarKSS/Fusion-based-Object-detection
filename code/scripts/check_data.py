#!/usr/bin/env python3
"""Debug/sanity check of the prepared subset (kept separate from the main pipeline).

Loads a few frames and verifies: files parse, image size, point count, calibration is a
proper rigid transform, and that LiDAR points actually land inside the image.
If the 'in image' fraction is ~0, the calib chain or file pairing is wrong.

python scripts/check_data.py --root data/fusion_subset/training --frames data/fusion_subset/ImageSets/fusion.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.kitti_io import (frame_path, load_image, load_labels, load_velodyne,  # noqa: E402
                             read_calib, read_frame_list)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, type=Path)
ap.add_argument("--frames", required=True, type=Path)
ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()

for f in read_frame_list(a.frames)[: a.n]:
    img = load_image(frame_path(a.root, "image", f))
    pts = load_velodyne(frame_path(a.root, "velodyne", f))
    cal = read_calib(frame_path(a.root, "calib", f))
    objs = load_labels(frame_path(a.root, "label", f))

    R = cal.Tr_velo_to_cam[:, :3]
    ortho_err = np.abs(R @ R.T - np.eye(3)).max()

    # quick projection count only (full projection + plots is Step 2)
    xyz1 = np.c_[pts[:, :3], np.ones(len(pts))]
    cam = (cal.velo_to_rect @ xyz1.T)
    front = cam[2] > 0.1
    uvw = cal.P2 @ cam[:, front]
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    H, W = img.shape[:2]
    inside = ((u >= 0) & (u < W) & (v >= 0) & (v < H)).sum()

    print(f"[{f}] image {W}x{H} | points {len(pts):>6} | in-image {inside:>6} "
          f"({inside / len(pts):.1%}) | objects {len(objs)} "
          f"| R orthonormal err {ortho_err:.1e}")
print("done — expect roughly 15-25% of points in-image for real KITTI frames")
