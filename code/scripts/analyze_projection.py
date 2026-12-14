#!/usr/bin/env python3
"""Step 2 analysis (kept separate from the pipeline): WHERE and WHY LiDAR->image projection misaligns.

Per ground-truth object (Car / Pedestrian / Cyclist) on all subset frames:
  n_pts       LiDAR points inside the 3D box                       -> sparsity vs distance
  align_frac  share of those points whose projection lands inside the 2D label box (+2 px)
              -> calibration / labelling consistency (should be ~1.0)
  bleed       points drawn on the object in the image that are actually BEHIND it
              (depth > box far side + 1 m) and that a nearer LiDAR point hides in the same
              image cell -> the camera cannot see them; the LiDAR could, because it sits
              ~0.3 m behind and ~0.1 m above camera 2 (parallax / "see-through" points)
  iou_proj    IoU of the 2D box enclosing the projected 3D box vs the 2D label box

Outputs (in --out):
  per_object.csv, summary_by_band.csv / .md, frame_stats.csv
  crops/bleed_*.png  near objects with the most see-through points (left: all points, right: flagged)
  crops/sparse_*.png far objects with very few points

python scripts/analyze_projection.py --root <subset>/training --frames <subset>/ImageSets/fusion.txt --out outputs/step2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.calib import box3d_corners, iou2d, points_in_box3d, projected_box2d, rect_to_img, velo_to_rect  # noqa: E402
from fusion.kitti_io import (distance_band, frame_path, load_image, load_labels, load_velodyne,  # noqa: E402
                             read_calib, read_frame_list)
from fusion.viz import draw_box2d, draw_points, put_label  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
BANDS = ("0-20m", "20-40m", ">40m")
CELL = 4            # z-buffer cell size in pixels (~one LiDAR beam row in KITTI)
BEHIND_M = 1.0      # how far behind the box a point must be to count as "behind the object"
OCCL_M = 1.5        # depth gap to the nearest point in the same cell that makes a point camera-occluded


def occluded_mask(uv: np.ndarray, depth: np.ndarray, shape) -> np.ndarray:
    """True for points that have a clearly nearer LiDAR point in the same image cell."""
    h, w = shape[:2]
    cu, cv_ = (uv[:, 0] // CELL).astype(int), (uv[:, 1] // CELL).astype(int)
    cell = cv_ * (w // CELL + 1) + cu
    zmin = np.full(cell.max() + 1, np.inf)
    np.minimum.at(zmin, cell, depth)
    return depth > zmin[cell] + OCCL_M + 0.05 * zmin[cell]


def analyze_frame(root: Path, fid: str):
    img_shape = cv2.imread(str(frame_path(root, "image", fid)), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape
    img_shape = (img_shape[0] * 2, img_shape[1] * 2)
    pts = load_velodyne(frame_path(root, "velodyne", fid))
    cal = read_calib(frame_path(root, "calib", fid))
    objs = [o for o in load_labels(frame_path(root, "label", fid)) if o.type in CLASSES]

    rect = velo_to_rect(pts, cal)
    front = rect[:, 2] > 0.1
    rect = rect[front]
    uv, depth = rect_to_img(rect, cal)
    h, w = img_shape
    inimg = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    occl = np.zeros(len(rect), bool)
    occl[inimg] = occluded_mask(uv[inimg], depth[inimg], img_shape)

    rows = []
    for k, o in enumerate(objs):
        inbox = points_in_box3d(rect, o)
        x1, y1, x2, y2 = o.bbox
        in2d = inimg & (uv[:, 0] >= x1 - 2) & (uv[:, 0] <= x2 + 2) & (uv[:, 1] >= y1 - 2) & (uv[:, 1] <= y2 + 2)
        zfar = box3d_corners(o)[:, 2].max()
        bleed = in2d & ~inbox & occl & (depth > zfar + BEHIND_M)
        n = int(inbox.sum())
        pb = projected_box2d(o, cal, img_shape)
        rows.append(dict(
            frame=fid, obj=k, cls=o.type, dist=round(o.distance, 2), band=distance_band(o.distance),
            trunc=o.truncation, occ=o.occlusion, n_pts=n,
            align_frac=(int((inbox & in2d).sum()) / n) if n else np.nan,
            bleed=int(bleed.sum()),
            bleed_frac=int(bleed.sum()) / max(1, int((inbox & in2d).sum()) + int(bleed.sum())),
            iou_proj=iou2d(pb, o.bbox) if pb is not None else np.nan,
        ))
    stats = dict(frame=fid, pts_total=len(pts), pts_in_image=int(inimg.sum()),
                 pct_occluded=100 * occl[inimg].mean() if inimg.any() else 0.0)
    return rows, stats


def crop_figure(root: Path, fid: str, obj_idx: int, out: Path, title: str, max_depth: float = 70.0):
    img = load_image(frame_path(root, "image", fid))
    pts = load_velodyne(frame_path(root, "velodyne", fid))
    cal = read_calib(frame_path(root, "calib", fid))
    o = [x for x in load_labels(frame_path(root, "label", fid)) if x.type in CLASSES][obj_idx]

    rect = velo_to_rect(pts, cal)
    rect = rect[rect[:, 2] > 0.1]
    uv, depth = rect_to_img(rect, cal)
    m = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
    uv, depth, rect = uv[m], depth[m], rect[m]
    occl = occluded_mask(uv, depth, img.shape)
    zfar = box3d_corners(o)[:, 2].max()
    x1, y1, x2, y2 = o.bbox
    in2d = (uv[:, 0] >= x1 - 2) & (uv[:, 0] <= x2 + 2) & (uv[:, 1] >= y1 - 2) & (uv[:, 1] <= y2 + 2)
    flag = in2d & ~points_in_box3d(rect, o) & occl & (depth > zfar + BEHIND_M)

    pad = 25
    cx1, cy1 = max(int(x1) - pad, 0), max(int(y1) - pad, 0)
    cx2, cy2 = min(int(x2) + pad, img.shape[1]), min(int(y2) + pad, img.shape[0])
    scale = max(2, min(6, int(360 / max(cy2 - cy1, 1))))

    def panel(highlight: bool):
        p = draw_points(img.copy(), uv, depth, max_depth)
        draw_box2d(p, o.bbox, (255, 255, 255), 1)
        p = cv2.resize(p[cy1:cy2, cx1:cx2], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if highlight:  # rings drawn after scaling so they stay small
            for u, v in uv[flag]:
                c = (int((u - cx1 + 0.5) * scale), int((v - cy1 + 0.5) * scale))
                cv2.circle(p, c, max(2, scale // 2 + 1), (255, 255, 255), 1, cv2.LINE_AA)
        return p

    left, right = panel(False), panel(True)
    put_label(left, "LiDAR points by depth", (6, 18))
    put_label(right, f"white rings: behind object, hidden from camera ({int(flag.sum())})", (6, 18))
    fig = np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])
    bar = np.zeros((26, fig.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([bar, fig]))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["cls", "band"])
    s = pd.DataFrame({
        "objects": g.size(),
        "median_pts": g["n_pts"].median(),
        "pct_<5_pts": g["n_pts"].apply(lambda x: 100 * (x < 5).mean()),
        "align_frac_median": g["align_frac"].median(),
        "pct_with_bleed": g["bleed"].apply(lambda x: 100 * (x > 0).mean()),
        "bleed_frac_mean": g["bleed_frac"].mean(),
        "iou_proj_median(unocc,untrunc)": df[(df.trunc < 0.15) & (df.occ == 0)].groupby(["cls", "band"])["iou_proj"].median(),
    })
    order = pd.MultiIndex.from_product([CLASSES, BANDS], names=["cls", "band"])
    return s.reindex(order).dropna(how="all").round(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (quick test)")
    ap.add_argument("--crops", type=int, default=4)
    a = ap.parse_args()
    (a.out / "crops").mkdir(parents=True, exist_ok=True)

    frames = read_frame_list(a.frames)[: a.limit]
    rows, fstats = [], []
    for i, fid in enumerate(frames):
        r, s = analyze_frame(a.root, fid)
        rows += r
        fstats.append(s)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)} frames")
    df, fs = pd.DataFrame(rows), pd.DataFrame(fstats)
    df.to_csv(a.out / "per_object.csv", index=False)
    fs.to_csv(a.out / "frame_stats.csv", index=False)

    summ = summarize(df)
    summ.to_csv(a.out / "summary_by_band.csv")
    try:
        md = summ.to_markdown()
    except ImportError:          # needs 'tabulate'
        md = summ.to_string()
    (a.out / "summary_by_band.md").write_text(md)

    print(f"\n{len(frames)} frames, {len(df)} objects | points in image per frame: "
          f"{fs.pts_in_image.mean():.0f} of {fs.pts_total.mean():.0f} | "
          f"camera-occluded LiDAR points: {fs.pct_occluded.mean():.1f}% of in-image points")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ)

    # example crops: near objects with most see-through points, far objects with fewest points
    near = df[(df.band == "0-20m") & (df.trunc < 0.3)].sort_values("bleed", ascending=False).head(a.crops)
    for j, r in enumerate(near.itertuples()):
        crop_figure(a.root, r.frame, r.obj, a.out / "crops" / f"bleed_{j}_{r.frame}.png",
                    f"{r.frame} {r.cls} at {r.dist:.1f} m: {r.bleed} LiDAR points behind it are drawn on it")
    # far, fully visible cars with very few points (pure sparsity, not occlusion)
    far = df[(df.band == ">40m") & (df.cls == "Car") & (df.occ == 0) & (df.n_pts.between(1, 10))]
    for j, r in enumerate(far.sort_values("dist", ascending=False).head(a.crops).itertuples()):
        crop_figure(a.root, r.frame, r.obj, a.out / "crops" / f"sparse_{j}_{r.frame}.png",
                    f"{r.frame} {r.cls} at {r.dist:.1f} m (not occluded): only {r.n_pts} LiDAR points on the object")
    # labelled objects the LiDAR does not hit at all (camera-only evidence)
    zero = df[(df.n_pts == 0)].sort_values("dist", ascending=False).head(a.crops)
    for j, r in enumerate(zero.itertuples()):
        crop_figure(a.root, r.frame, r.obj, a.out / "crops" / f"zero_{j}_{r.frame}.png",
                    f"{r.frame} {r.cls} at {r.dist:.1f} m, occlusion {r.occ}: 0 LiDAR points (points shown hit occluders)")
    print(f"objects with 0 LiDAR points: {int((df.n_pts == 0).sum())} of {len(df)} "
          f"({100 * (df.n_pts == 0).mean():.1f}%), by occlusion level: {df[df.n_pts == 0].occ.value_counts().to_dict()}")
    print("crops written to", a.out / "crops")


if __name__ == "__main__":
    main()
