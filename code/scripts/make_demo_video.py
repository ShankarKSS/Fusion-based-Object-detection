#!/usr/bin/env python3
"""Step 7: <= 1 min demo video, rendered from the project outputs (CPU, ~2-4 min).

Segments (15 fps, 1920x720, H.264):
  1. title card                                                    ~3 s
  2. LiDAR -> image projection: points appear by depth (0 -> 70 m)  4 frames x ~2.3 s
  3. detections side by side: ground truth | camera | LiDAR | fused 8 frames x 4.5 s, with a caption each
  4. results card: key numbers read from the evaluation files       ~5 s
KITTI 3D-object frames are independent snapshots (not a continuous drive), so segment 3 is a
captioned sequence of frames.

python scripts/make_demo_video.py --root <subset>/training --frames <ids.txt> \
    --camera outputs/step3/camera --lidar outputs/step3/lidar --fused outputs/step4/fused3d \
    --results outputs/step4/eval/results.csv --out outputs/demo.mp4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fusion.calib import velo_to_img  # noqa: E402
from fusion.kitti_io import frame_path, load_image, load_labels, load_velodyne, read_calib, read_frame_list  # noqa: E402
from fusion.viz import depth_colorbar, draw_box2d, draw_points  # noqa: E402
from visualize_dets import gt_panel, panel  # noqa: E402

W, H, FPS = 1920, 720, 15
BG, INK, INK2, ACCENT = (25, 25, 25), (239, 239, 239), (156, 156, 156), (237, 140, 51)  # RGB

PROJ_IDS = ["005879", "000001", "003004", "007449"]
DET_CASES = [  # frame, caption (what the fused panel shows; from the Step 4/5 figures)
    ("003004", "Parked row: fusion removes LiDAR's 5 false positives (one correct car lost)"),
    ("000001", "LiDAR 'car' on the guardrail removed; the true car's score rises 0.50 -> 0.94"),
    ("001587", "A large LiDAR false positive on the grass has no camera support and is removed"),
    ("004528", "Cars at 65-67 m: weak LiDAR scores boosted by camera agreement (0.40 -> 0.86)"),
    ("005879", "LiDAR 'pedestrian' beside a parked car removed"),
    ("001714", "Crowd: pedestrian confidence rises, but matching becomes ambiguous in groups"),
    ("004338", "Rider: camera says pedestrian, LiDAR says cyclist -> no match, cyclist lost"),
    ("007449", "Shared error: both sensors box the occluded car at 27 m, so fusion keeps it"),
]


def font(size: int, bold: bool = False, mono: bool = False):
    import matplotlib

    name = ("DejaVuSansMono" if mono else "DejaVuSans") + ("-Bold" if bold else "") + ".ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def text_card(lines) -> np.ndarray:
    """lines: [(text, size, rgb, bold[, mono])] centred vertically, left aligned."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    fonts = [font(ln[1], ln[3], ln[4] if len(ln) > 4 else False) for ln in lines]
    heights = [f.getbbox("Ag")[3] + 14 for f in fonts]
    y = (H - sum(heights)) // 2
    for (t, _, c, *_), f, h in zip(lines, fonts, heights):
        d.text((120, y), t, font=f, fill=c)
        y += h
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def caption_bar(width: int, text: str, height: int = 56, size: int = 26, color=INK) -> np.ndarray:
    im = Image.new("RGB", (width, height), BG)
    ImageDraw.Draw(im).text((24, (height - size) // 2 - 2), text, font=font(size), fill=color)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def fit(img: np.ndarray) -> np.ndarray:
    """Letterbox any image onto the WxH canvas."""
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), BG[::-1], np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


class Writer:
    def __init__(self, path: Path):
        self.path = path
        if shutil.which("ffmpeg"):
            self.p = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                 "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
            self.cv = None
        else:  # fallback without ffmpeg
            self.p, self.cv = None, cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        self.n, self.last = 0, None

    def put(self, frame: np.ndarray, seconds: float = 0.0, fade: float = 0.3):
        if self.last is not None and fade > 0:          # short crossfade from the previous shot
            k = max(1, int(fade * FPS))
            for i in range(1, k + 1):
                self._w(cv2.addWeighted(self.last, 1 - i / k, frame, i / k, 0))
        for _ in range(max(1, int(round(seconds * FPS)))):
            self._w(frame)
        self.last = frame

    def _w(self, f):
        (self.p.stdin.write(f.tobytes()) if self.p else self.cv.write(f))
        self.n += 1

    def close(self):
        if self.p:
            self.p.stdin.close()
            self.p.wait()
        else:
            self.cv.release()
        return self.n / FPS


def projection_shots(root: Path, fid: str, seconds: float):
    """Frames where LiDAR points appear from near to far, then a hold."""
    img = load_image(frame_path(root, "image", fid))
    cal = read_calib(frame_path(root, "calib", fid))
    pts = load_velodyne(frame_path(root, "velodyne", fid))
    uv, depth, m = velo_to_img(pts, cal, img.shape)
    uv, depth = uv[m], depth[m]
    gts = [g for g in load_labels(frame_path(root, "label", fid)) if g.type != "DontCare"]
    bar = depth_colorbar(img.shape[1])
    steps = int(seconds * 0.6 * FPS)
    order = np.argsort(depth)
    out, base = [], img.copy()
    drawn = 0
    for k in range(1, steps + 1):                     # incremental: only new (farther) points each step
        dmax = 70.0 * k / steps
        nxt = np.searchsorted(depth[order], dmax)
        sel = order[drawn:nxt]
        if len(sel):
            draw_points(base, uv[sel], depth[sel])
        drawn = nxt
        frame = base.copy()
        for g in gts:
            draw_box2d(frame, g.bbox, (255, 255, 255), 1)
        stack = np.vstack([caption_bar(img.shape[1], f"{fid}   LiDAR points projected into the camera, "
                                       f"coloured by depth  (0 - {dmax:.0f} m)", 40, 20), frame, bar])
        out.append(fit(stack))
    return out


def results_card(results: Path, timings: dict, calib_csv: Path | None, n_frames: int) -> np.ndarray:
    r = pd.read_csv(results)

    def ap(method, cls, metric, band="all"):
        v = r[(r.method == method) & (r.cls == cls) & (r.metric == metric) & (r.band == band)].AP
        return float(v.iloc[0]) if len(v) else float("nan")

    lines = [(f"Results on {n_frames} KITTI frames (moderate, AP|R40)", 40, INK, True), ("", 14, INK, False)]
    rows = [(f"{cls} 3D AP", ap("lidar", cls, "3d"), ap("fused3d", cls, "3d")) for cls in ("Pedestrian", "Cyclist", "Car")]
    rows.append(("Car >40 m 2D AP", ap("lidar", "Car", "bbox", ">40m"), ap("fused3d", "Car", "bbox", ">40m")))
    lines.append((f"{'':<17}{'LiDAR':>7}{'fused':>9}{'change':>9}", 28, INK2, False, True))
    for name, a, b in rows:
        if np.isfinite(a) and np.isfinite(b):
            lines.append((f"{name:<17}{a:7.1f}{b:9.1f}{b - a:+9.1f}", 28, INK, False, True))
    if timings:
        lines.append(("", 10, INK, False))
        lines.append(("Runtime per frame (T4):  " + "   ".join(f"{k} {v:.0f} ms" for k, v in timings.items()),
                      24, INK2, False))
    if calib_csv and calib_csv.exists():
        c = pd.read_csv(calib_csv).set_index("perturbation")
        col = "fused3d 3D mean"
        tr = [k for k in c.index if k.startswith(("lateral", "vertical"))]
        if "yaw 1 deg" in c.index and "none" in c.index and tr:
            base = c.loc["none", col]
            worst_tr = base - c.loc[tr, col].min()
            lines.append((f"Calibration: 1 deg yaw error -> fused 3D AP {base:.1f} -> {c.loc['yaw 1 deg', col]:.1f};  "
                          f"up to 20 cm shift costs {worst_tr:.1f} AP", 24, ACCENT, False))
    return text_card(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--camera", required=True, type=Path)
    ap.add_argument("--lidar", required=True, type=Path)
    ap.add_argument("--fused", required=True, type=Path, help="fused3d folder")
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--calib-csv", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--proj-ids", nargs="*", default=PROJ_IDS)
    ap.add_argument("--det-seconds", type=float, default=4.5, help="hold per detection shot")
    ap.add_argument("--det-ids", nargs="*", default=None, help="override the captioned frames (generic captions)")
    ap.add_argument("--stills", type=Path, default=None, help="also save one PNG per shot here (to check)")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.stills:
        a.stills.mkdir(parents=True, exist_ok=True)

    n_frames = len(read_frame_list(a.frames))
    timings = {}
    for name, folder in (("camera", a.camera), ("LiDAR", a.lidar), ("camera+LiDAR+fusion", a.fused)):
        t = folder / "timing.csv"
        if t.exists():
            timings[name] = float(pd.read_csv(t).total_ms.median())

    w = Writer(a.out)
    title = text_card([("Camera + LiDAR fusion on KITTI", 54, INK, True),
                       ("YOLO11 (camera)  +  PointPillars (LiDAR)  ->  late fusion", 32, INK2, False),
                       (f"{n_frames} validation frames that neither detector was trained on", 26, INK2, False)])
    w.put(title, 3.0, fade=0)
    if a.stills:
        cv2.imwrite(str(a.stills / "00_title.png"), title)

    for i, fid in enumerate([f for f in a.proj_ids if frame_path(a.root, "image", f).exists()]):
        shots = projection_shots(a.root, fid, 2.0)
        w.put(shots[0], 0.0)
        for s in shots[1:]:
            w.put(s, 0.0, fade=0)
        w.put(shots[-1], 0.8, fade=0)
        if a.stills:
            cv2.imwrite(str(a.stills / f"10_proj_{fid}.png"), shots[-1])
        print(f"  projection {fid}")

    cases = [(f"{int(i):06d}", f"Frame {int(i):06d}: ground truth, camera, LiDAR and fused detections")
             for i in a.det_ids] if a.det_ids else DET_CASES
    for fid, cap in cases:
        if not frame_path(a.root, "image", fid).exists():
            continue
        img = load_image(frame_path(a.root, "image", fid))
        cal = read_calib(frame_path(a.root, "calib", fid))
        gts = [g for g in load_labels(frame_path(a.root, "label", fid)) if g.type != "DontCare"]
        raw = [gt_panel(img, cal, gts, fid, with_title=False)]
        for name, folder in (("camera", a.camera), ("LiDAR", a.lidar), ("fused", a.fused)):
            raw.append(panel(img, cal, gts, load_labels(folder / "data" / f"{fid}.txt"), name, 0.3, with_title=False))
        h = min(p.shape[0] for p, _ in raw)
        pans = [np.vstack([caption_bar(p.shape[1], t, 40, 26, INK2), p[:h]]) for p, t in raw]
        grid = np.vstack([np.hstack(pans[:2]), np.hstack(pans[2:])])
        shot = fit(np.vstack([grid, caption_bar(grid.shape[1], cap, 70, 34, INK)]))
        w.put(shot, a.det_seconds)
        if a.stills:
            cv2.imwrite(str(a.stills / f"20_dets_{fid}.png"), shot)
        print(f"  detections {fid}")

    card = results_card(a.results, timings, a.calib_csv, n_frames)
    w.put(card, 5.0)
    if a.stills:
        cv2.imwrite(str(a.stills / "30_results.png"), card)
    dur = w.close()
    print(f"wrote {a.out}  ({dur:.1f} s, {W}x{H} @ {FPS} fps)")


if __name__ == "__main__":
    main()
