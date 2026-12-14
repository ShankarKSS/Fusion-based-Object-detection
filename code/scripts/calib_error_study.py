#!/usr/bin/env python3
"""Step 6B: calibration-error study — how a wrong LiDAR->camera extrinsic degrades projection and fusion.

The detections stay fixed (no retraining, no GPU). Only the extrinsic Tr_velo_to_cam used to bring
LiDAR into the image is perturbed (fusion.calib.perturb_calib):
  rotation    yaw (about LiDAR z) and pitch (about LiDAR y): 0.5, 1, 2 degrees
  translation lateral (LiDAR y) and vertical (LiDAR z):      5, 10, 20 cm

For each perturbation:
  projection  mean corner shift of the projected GT 3D boxes (px) per distance band, and the share of
              each object's LiDAR points that still land inside its 2D box (Step 2's align_frac)
  fusion      LiDAR boxes are projected with the WRONG extrinsic for association with the camera
              (their 3D boxes stay correct), fusion re-runs with the Step 4 rule, and
              fused2d (2D AP) and fused3d (3D AP) are evaluated. Also: % of LiDAR boxes matched.

Outputs: calib_error.csv/.md, calib_error_plot.png, calib_error_<frame>.png (points: true vs perturbed)

python scripts/calib_error_study.py --gt-root <subset>/training --frames <ids.txt> \
    --camera <step3>/camera --lidar <step3>/lidar --out outputs/step6/calib --figure-frame 005879
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.calib import box3d_corners, perturb_calib, points_in_box3d, rect_to_img, rect_to_velo, velo_to_rect  # noqa: E402
from fusion.evaluation import evaluate  # noqa: E402
from fusion.kitti_io import (distance_band, frame_path, load_image, load_labels, load_velodyne,  # noqa: E402
                             read_calib, read_frame_list)
from fusion.late_fusion import FusionCfg, fuse_frame  # noqa: E402
from fusion.viz import draw_box2d, draw_points, title_bar  # noqa: E402

CLS = ("Car", "Pedestrian", "Cyclist")
BANDS = ("0-20m", "20-40m", ">40m")


def perturbations(rots, trans):
    out = [("none", "none", 0.0, (0, 0, 0), (0, 0, 0))]
    for r in rots:
        out.append((f"yaw {r:g} deg", "yaw", r, (0, 0, r), (0, 0, 0)))
        out.append((f"pitch {r:g} deg", "pitch", r, (0, r, 0), (0, 0, 0)))
    for t in trans:
        out.append((f"lateral {t * 100:g} cm", "lateral", t * 100, (0, 0, 0), (0, t, 0)))
        out.append((f"vertical {t * 100:g} cm", "vertical", t * 100, (0, 0, 0), (0, 0, t)))
    return out


def project_rect_with(cal_true, cal_p, pts_rect):
    """Points given in the TRUE rectified frame, projected through the perturbed extrinsic."""
    uv, depth = rect_to_img(velo_to_rect(rect_to_velo(pts_rect, cal_true), cal_p), cal_p)
    return uv, depth


def bbox_with(cal_true, cal_p, obj, shape):
    uv, depth = project_rect_with(cal_true, cal_p, box3d_corners(obj))
    if (depth <= 0.1).any():
        return None
    h, w = shape
    x1, y1 = np.clip(uv.min(0), 0, [w - 1, h - 1])
    x2, y2 = np.clip(uv.max(0), 0, [w - 1, h - 1])
    return None if x2 <= x1 or y2 <= y1 else np.array([x1, y1, x2, y2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--camera", required=True, type=Path)
    ap.add_argument("--lidar", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rot", nargs="+", type=float, default=[0.5, 1.0, 2.0], help="degrees")
    ap.add_argument("--trans", nargs="+", type=float, default=[0.05, 0.10, 0.20], help="metres")
    ap.add_argument("--figure-frame", default=None)
    ap.add_argument("--plot-only", action="store_true", help="redraw the plot from calib_error.csv")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames = read_frame_list(a.frames)
    t0 = time.time()

    if a.plot_only:
        df = pd.read_csv(a.out / "calib_error.csv")
        cam = {f: load_labels(a.camera / "data" / f"{f}.txt") for f in frames}
        lid = {f: [d for d in load_labels(a.lidar / "data" / f"{f}.txt") if d.type in CLS] for f in frames}
        ref = {"camera 2D mean": float(evaluate(frames, a.gt_root, dets=cam, metrics=("bbox",), bands=("all",)).AP.mean()),
               "LiDAR 3D mean": float(evaluate(frames, a.gt_root, dets=lid, metrics=("3d",), bands=("all",)).AP.mean())}
        plot(df, ref, a.out / "calib_error_plot.png")
        print("redrew", a.out / "calib_error_plot.png", ref)
        return

    # ---- load everything once
    from PIL import Image

    data = {}
    for i, f in enumerate(frames):
        cal = read_calib(frame_path(a.gt_root, "calib", f))
        w, h = Image.open(frame_path(a.gt_root, "image", f)).size
        gts = [g for g in load_labels(frame_path(a.gt_root, "label", f)) if g.type in CLS]
        pts = load_velodyne(frame_path(a.gt_root, "velodyne", f))[:, :3].astype(np.float64)
        rect = velo_to_rect(pts, cal)
        obj_pts = [rect[points_in_box3d(rect, g)] for g in gts]      # each object's own points (true frame)
        data[f] = dict(cal=cal, shape=(h, w), gts=gts, obj_pts=obj_pts,
                       cam=load_labels(a.camera / "data" / f"{f}.txt"),
                       lid=[d for d in load_labels(a.lidar / "data" / f"{f}.txt") if d.type in CLS])
        if (i + 1) % 200 == 0:
            print(f"  loaded {i + 1}/{len(frames)} frames ({time.time() - t0:.0f} s)")

    cfg = FusionCfg()
    rows = []
    for name, kind, mag, rot, tr in perturbations(a.rot, a.trans):
        shift = {b: [] for b in BANDS}
        align = {b: [] for b in BANDS}
        f2, f3, nm, nl = {}, {}, 0, 0
        for f, d in data.items():
            cal_p = perturb_calib(d["cal"], rot_deg=rot, trans_m=tr)
            for g, op in zip(d["gts"], d["obj_pts"]):
                b = distance_band(g.distance)
                c = box3d_corners(g)
                uv0, z0 = rect_to_img(c, d["cal"])
                uv1, z1 = project_rect_with(d["cal"], cal_p, c)
                if (z0 > 0.1).all() and (z1 > 0.1).all():
                    shift[b].append(float(np.linalg.norm(uv1 - uv0, axis=1).mean()))
                if len(op):
                    uv, _ = project_rect_with(d["cal"], cal_p, op)
                    x1, y1, x2, y2 = g.bbox
                    inside = (uv[:, 0] >= x1 - 2) & (uv[:, 0] <= x2 + 2) & (uv[:, 1] >= y1 - 2) & (uv[:, 1] <= y2 + 2)
                    align[b].append(float(inside.mean()))
            lid_p = []
            for o in d["lid"]:                       # association uses the mis-projected 2D box
                bb = bbox_with(d["cal"], cal_p, o, d["shape"])
                if bb is not None:
                    o2 = copy.copy(o)
                    o2.bbox = bb
                    lid_p.append(o2)
            a3, a2, info = fuse_frame(lid_p, d["cam"], cfg)
            f3[f], f2[f] = a3, a2
            nm, nl = nm + info["n_matched"], nl + len(d["lid"])
        r2 = evaluate(frames, a.gt_root, dets=f2, metrics=("bbox",), bands=("all",))
        r3 = evaluate(frames, a.gt_root, dets=f3, metrics=("3d",), bands=("all",))
        row = dict(perturbation=name, kind=kind, magnitude=mag, matched_pct=100 * nm / max(nl, 1))
        for b in BANDS:
            row[f"shift_px {b}"] = float(np.median(shift[b])) if shift[b] else np.nan
            row[f"align {b}"] = float(np.mean(align[b])) if align[b] else np.nan
        for c in CLS:
            row[f"fused2d 2D {c}"] = float(r2[(r2.cls == c)].AP.iloc[0])
            row[f"fused3d 3D {c}"] = float(r3[(r3.cls == c)].AP.iloc[0])
        row["fused2d 2D mean"] = np.nanmean([row[f"fused2d 2D {c}"] for c in CLS])
        row["fused3d 3D mean"] = np.nanmean([row[f"fused3d 3D {c}"] for c in CLS])
        rows.append(row)
        print(f"  {name:<18} shift {row['shift_px 20-40m']:6.1f} px @20-40m | matched {row['matched_pct']:5.1f}% | "
              f"fused2d {row['fused2d 2D mean']:5.1f} | fused3d {row['fused3d 3D mean']:5.1f}  ({time.time() - t0:.0f} s)")

    # single-sensor references (unaffected by the extrinsic)
    rc = evaluate(frames, a.gt_root, dets={f: d["cam"] for f, d in data.items()}, metrics=("bbox",), bands=("all",))
    rl = evaluate(frames, a.gt_root, dets={f: d["lid"] for f, d in data.items()}, metrics=("3d",), bands=("all",))
    ref = {"camera 2D mean": float(rc.AP.mean()), "LiDAR 3D mean": float(rl.AP.mean())}

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "calib_error.csv", index=False)
    show = df.drop(columns=["kind", "magnitude"]).set_index("perturbation").round(2)
    try:
        tab = show.to_markdown()
    except ImportError:
        tab = "```\n" + show.to_string() + "\n```"
    (a.out / "calib_error.md").write_text(
        "# Step 6B — calibration error (detections fixed, extrinsic perturbed)\n\n"
        f"References (no calibration involved): camera-only 2D mean AP {ref['camera 2D mean']:.2f}, "
        f"LiDAR-only 3D mean AP {ref['LiDAR 3D mean']:.2f}\n\n"
        "shift_px = median mean-corner displacement of projected GT boxes; align = share of an object's LiDAR "
        "points still inside its 2D box; matched_pct = LiDAR boxes associated with a camera box.\n\n" + tab + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(show[["matched_pct", "shift_px 0-20m", "shift_px 20-40m", "shift_px >40m", "align 20-40m",
                    "fused2d 2D mean", "fused3d 3D mean"]])
    print(f"references: camera 2D mean {ref['camera 2D mean']:.2f} | LiDAR 3D mean {ref['LiDAR 3D mean']:.2f}")

    plot(df, ref, a.out / "calib_error_plot.png")
    if a.figure_frame:
        figure(a, a.figure_frame, perturbations(a.rot, a.trans))
    print("wrote", a.out)


# ------------------------------------------------------------------ figures
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"yaw": ("#257de0", "o"), "pitch": ("#f47230", "s"), "lateral": ("#257de0", "o"), "vertical": ("#f47230", "s")}


def plot(df: pd.DataFrame, ref: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = df[df.kind == "none"].iloc[0]
    cols = [("shift_px 20-40m", "Projection shift at 20-40 m (px)", None),
            ("matched_pct", "LiDAR boxes matched to camera (%)", None),
            ("fused2d 2D mean", "fused2d: 2D AP, mean of 3 classes", ("camera only", ref["camera 2D mean"])),
            ("fused3d 3D mean", "fused3d: 3D AP, mean of 3 classes", ("LiDAR only", ref["LiDAR 3D mean"]))]
    groups = [("Rotation error (degrees)", ("yaw", "pitch")), ("Translation error (cm)", ("lateral", "vertical"))]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), facecolor="white", sharey="col")
    for r, (xlabel, kinds) in enumerate(groups):
        for c, (col, title, refline) in enumerate(cols):
            ax = axes[r, c]
            ends = []
            for k in kinds:
                s = df[df.kind == k].sort_values("magnitude")
                x = np.r_[0, s.magnitude.values]
                y = np.r_[base[col], s[col].values]
                color, marker = SERIES[k]
                ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, zorder=3)
                ends.append((y[-1], x[-1], k))
            lo, hi = ax.get_ylim()
            ends.sort()
            close = len(ends) == 2 and abs(ends[1][0] - ends[0][0]) < 0.06 * (hi - lo)
            for n, (ye, xe, k) in enumerate(ends):      # spread labels that would overprint
                dy = (-7 if n == 0 else 7) if close else 0
                ax.annotate(k, (xe, ye), xytext=(7, dy), textcoords="offset points", va="center",
                            fontsize=9, color=INK2)
            if refline:
                ax.axhline(refline[1], color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
                ax.annotate(refline[0], (0, refline[1]), xytext=(2, 4), textcoords="offset points",
                            fontsize=8.5, color=INK2)
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlabel(xlabel, fontsize=9, color=INK2)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.margins(x=0.18)
            ax.tick_params(labelleft=True)
    handles = [plt.Line2D([], [], color=SERIES[k][0], marker=SERIES[k][1], lw=2, ms=7, mec="white") for k in ("yaw", "pitch")]
    fig.legend(handles, ["yaw / lateral", "pitch / vertical"], loc="upper right", frameon=False, fontsize=9,
               labelcolor=INK2, ncol=2)
    fig.suptitle("Calibration error: projection, association and fused AP (detections unchanged)", x=0.01,
                 ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def figure(a, fid: str, perts) -> None:
    root = a.gt_root
    img = load_image(frame_path(root, "image", fid))
    cal = read_calib(frame_path(root, "calib", fid))
    pts = load_velodyne(frame_path(root, "velodyne", fid))[:, :3].astype(np.float64)
    gts = [g for g in load_labels(frame_path(root, "label", fid)) if g.type in CLS]
    pick = [p for p in perts if p[0] == "none"] + \
           [max((p for p in perts if p[1] == k), key=lambda p: p[2]) for k in ("yaw", "lateral")]
    panels = []
    for name, _, _, rot, tr in pick:
        cp = perturb_calib(cal, rot_deg=rot, trans_m=tr)
        rect = velo_to_rect(pts, cp)
        uv, depth = rect_to_img(rect, cp)
        m = (depth > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        p = draw_points(img.copy(), uv[m], depth[m])
        for g in gts:
            draw_box2d(p, g.bbox, (255, 255, 255), 2)
        label = "true calibration" if name == "none" else f"extrinsic error: {name}"
        panels.append(title_bar(p, f"{fid}  LiDAR points with {label}  (white = GT 2D boxes)"))
    cv2.imwrite(str(a.out / f"calib_error_{fid}.png"), np.vstack(panels))


if __name__ == "__main__":
    main()
