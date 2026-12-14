#!/usr/bin/env python3
"""Step 2: project LiDAR points (coloured by depth) and ground-truth 3D boxes into image_2.

For each selected frame writes outputs/step2/proj_<id>.png with three stacked panels:
  (a) LiDAR points coloured by depth
  (b) GT 3D boxes (projected) + GT 2D label boxes (thin white)
  (c) both overlaid
and once: calib_chain_<id>.txt with every matrix of the chain and a worked numeric example.

python scripts/project_lidar.py --root <subset>/training --frames <subset>/ImageSets/fusion.txt \
    --out outputs/step2 --num 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.calib import (box3d_corners, camera2_origin_in_rect, lidar_origin_in_rect,  # noqa: E402
                          points_in_box3d, velo_to_img, velo_to_img_matrix, velo_to_rect)
from fusion.kitti_io import (frame_path, load_image, load_labels, load_velodyne,  # noqa: E402
                             read_calib, read_frame_list)
from fusion.viz import (depth_colorbar, draw_box2d, draw_box3d, draw_points, put_label,  # noqa: E402
                        title_bar)

CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc")


def render(root: Path, fid: str, max_depth: float) -> np.ndarray:
    img = load_image(frame_path(root, "image", fid))
    pts = load_velodyne(frame_path(root, "velodyne", fid))
    cal = read_calib(frame_path(root, "calib", fid))
    objs = [o for o in load_labels(frame_path(root, "label", fid)) if o.type in CLASSES]

    uv, depth, m = velo_to_img(pts, cal, img.shape)
    a = draw_points(img.copy(), uv[m], depth[m], max_depth)

    b = img.copy()
    for o in objs:
        draw_box2d(b, o.bbox, (255, 255, 255), 1)
        draw_box3d(b, o, cal)
        put_label(b, f"{o.type} {o.distance:.0f}m", (int(o.bbox[0]), max(int(o.bbox[1]) - 4, 12)))

    c = draw_points(img.copy(), uv[m], depth[m], max_depth)
    for o in objs:
        draw_box3d(c, o, cal, color=(255, 255, 255), thickness=1)

    n_in = int(m.sum())
    panels = [
        title_bar(a, f"{fid}  (a) LiDAR -> image, coloured by depth   [{n_in} of {len(pts)} points in view]"),
        title_bar(b, f"{fid}  (b) GT 3D boxes projected (colour = class), GT 2D boxes (white)"),
        title_bar(c, f"{fid}  (c) overlay"),
        depth_colorbar(img.shape[1], max_depth),
    ]
    return np.vstack(panels)


def fmt(m: np.ndarray) -> str:
    return "\n".join("  [" + "  ".join(f"{v:12.6f}" for v in row) + " ]" for row in np.atleast_2d(m))


def calib_chain_report(root: Path, fid: str) -> str:
    cal = read_calib(frame_path(root, "calib", fid))
    pts = load_velodyne(frame_path(root, "velodyne", fid))
    objs = [o for o in load_labels(frame_path(root, "label", fid)) if o.type in CLASSES]

    # worked example: the LiDAR point nearest the centre of the first labelled object that has points
    rect_all = velo_to_rect(pts, cal)
    x_velo, src = None, "fallback point 10 m ahead of the LiDAR"
    for o in objs:
        inside = points_in_box3d(rect_all, o)
        if inside.any():
            ctr = box3d_corners(o).mean(0)
            k = np.flatnonzero(inside)[np.argmin(np.linalg.norm(rect_all[inside] - ctr, axis=1))]
            x_velo, src = pts[k, :3].astype(np.float64), f"LiDAR point inside the {o.type} at {o.distance:.1f} m"
            break
    if x_velo is None:
        x_velo = np.array([10.0, 0.0, 0.0])

    xh = np.append(x_velo, 1.0)
    x_cam0 = cal.Tr_4x4 @ xh
    x_rect = cal.R0_4x4 @ x_cam0
    uvw = cal.P2 @ x_rect
    u, v = uvw[:2] / uvw[2]
    M = velo_to_img_matrix(cal)
    lid = lidar_origin_in_rect(cal)
    cam2 = camera2_origin_in_rect(cal)

    return f"""KITTI calibration chain — frame {fid}
=========================================
LiDAR point X_velo (homogeneous)  ->  pixel (u, v) in image_2

  [u*w, v*w, w]^T = P2 . R0_rect . Tr_velo_to_cam . X_velo = M . X_velo,   u = u*w / w,  v = v*w / w

Tr_velo_to_cam (3x4, LiDAR -> unrectified camera 0, rigid R|t):
{fmt(cal.Tr_velo_to_cam)}

R0_rect (3x3, rectifying rotation, used as 4x4 with [0 0 0 1]):
{fmt(cal.R0_rect)}

P2 (3x4, rectified camera 0 -> image_2 pixels; fx, fy, cx, cy and camera-2 baseline):
{fmt(cal.P2)}
  fx = {cal.P2[0, 0]:.2f} px, fy = {cal.P2[1, 1]:.2f} px, cx = {cal.P2[0, 2]:.2f}, cy = {cal.P2[1, 2]:.2f}

Combined M = P2 . R0_rect . Tr_velo_to_cam (3x4):
{fmt(M)}

Sensor geometry in the rectified camera-0 frame (x right, y down, z forward), metres:
  LiDAR centre   : x={lid[0]:+.3f}  y={lid[1]:+.3f}  z={lid[2]:+.3f}   (behind / above the camera)
  camera 2 centre: x={cam2[0]:+.3f}  y={cam2[1]:+.3f}  z={cam2[2]:+.3f}
  -> the LiDAR and camera 2 view the scene from different points (parallax), see the analysis.

Worked example ({src}):
  X_velo   = [{x_velo[0]:9.4f} {x_velo[1]:9.4f} {x_velo[2]:9.4f} 1 ]
  X_cam0   = Tr . X_velo   = [{x_cam0[0]:9.4f} {x_cam0[1]:9.4f} {x_cam0[2]:9.4f} 1 ]
  X_rect   = R0 . X_cam0   = [{x_rect[0]:9.4f} {x_rect[1]:9.4f} {x_rect[2]:9.4f} 1 ]
  P2 . X_rect             = [{uvw[0]:11.4f} {uvw[1]:11.4f} {uvw[2]:9.4f} ]
  pixel (u, v)            = ({u:.1f}, {v:.1f}),  depth w = {uvw[2]:.2f} m
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="<subset>/training")
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ids", nargs="*", default=None, help="specific frame ids (default: --num evenly spaced)")
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--max-depth", type=float, default=70.0)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    frames = read_frame_list(a.frames)
    ids = [f"{int(i):06d}" for i in a.ids] if a.ids else \
        [frames[i] for i in np.linspace(0, len(frames) - 1, min(a.num, len(frames))).astype(int)]

    for fid in ids:
        out = a.out / f"proj_{fid}.png"
        cv2.imwrite(str(out), render(a.root, fid, a.max_depth))
        print("wrote", out)

    rep = calib_chain_report(a.root, ids[0])
    (a.out / f"calib_chain_{ids[0]}.txt").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
