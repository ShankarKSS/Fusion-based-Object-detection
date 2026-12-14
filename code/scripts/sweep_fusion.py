#!/usr/bin/env python3
"""Step 6A: compare late-fusion rules on the same detections (CPU, all in memory).

Each variant changes ONE thing relative to the Step 4 default, plus two combinations.
All variants are reported (they are an ablation on the evaluation frames, not a tuning
step: picking the best one and calling it "the" result would be test-set tuning).

Metrics (KITTI moderate, AP|R40, all distances unless noted):
  fused2d  2D AP per class, and Car 2D AP beyond 40 m   (vs camera)
  fused3d  3D and BEV AP per class                      (vs LiDAR)

python scripts/sweep_fusion.py --gt-root <subset>/training --frames <ids.txt> \
    --camera <step3>/camera --lidar <step3>/lidar --out outputs/step6/rules
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.evaluation import evaluate  # noqa: E402
from fusion.kitti_io import load_labels, read_frame_list  # noqa: E402
from fusion.late_fusion import FusionCfg, fuse_frame  # noqa: E402

CLS = ("Car", "Pedestrian", "Cyclist")
U = lambda v: {"Car": v, "Pedestrian": v, "Cyclist": v}  # noqa: E731  uniform IoU

VARIANTS = [
    ("default (Step 4)", {}),
    ("keep matched only", {"keep": "matched"}),
    ("score: average", {"score": "avg"}),
    ("score: max", {"score": "max"}),
    ("no camera-only penalty (x1.0)", {"camera_unmatched": 1.0}),
    ("no penalties (x1.0 both)", {"camera_unmatched": 1.0, "lidar_unmatched": 1.0}),
    ("uniform IoU 0.3", {"iou": U(0.3)}),
    ("uniform IoU 0.5", {"iou": U(0.5)}),
    ("uniform IoU 0.7", {"iou": U(0.7)}),
    ("Ped<->Cyc cross-class matching", {"cross_person": True}),
    ("no camera penalty + cross-class", {"camera_unmatched": 1.0, "cross_person": True}),
]


def ap(r: pd.DataFrame, cls: str, metric: str, band: str = "all") -> float:
    v = r[(r.cls == cls) & (r.metric == metric) & (r.band == band)].AP
    return float(v.iloc[0]) if len(v) else float("nan")


def md(df):
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--gt-root", required=True, type=Path)
    ap_.add_argument("--frames", required=True, type=Path)
    ap_.add_argument("--camera", required=True, type=Path)
    ap_.add_argument("--lidar", required=True, type=Path)
    ap_.add_argument("--out", required=True, type=Path)
    a = ap_.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    frames = read_frame_list(a.frames)
    cam = {f: load_labels(a.camera / "data" / f"{f}.txt") for f in frames}
    lid = {f: load_labels(a.lidar / "data" / f"{f}.txt") for f in frames}

    rows = []
    t0 = time.time()
    rc = evaluate(frames, a.gt_root, dets=cam, metrics=("bbox",), bands=("all", ">40m"))
    rl = evaluate(frames, a.gt_root, dets=lid, metrics=("bbox", "bev", "3d"), bands=("all", ">40m"))
    rows.append({"variant": "camera only", **{f"2D {c}": ap(rc, c, "bbox") for c in CLS},
                 "2D Car >40m": ap(rc, "Car", "bbox", ">40m")})
    rows.append({"variant": "LiDAR only", **{f"2D {c}": ap(rl, c, "bbox") for c in CLS},
                 "2D Car >40m": ap(rl, "Car", "bbox", ">40m"),
                 **{f"3D {c}": ap(rl, c, "3d") for c in CLS}, **{f"BEV {c}": ap(rl, c, "bev") for c in CLS}})
    print(f"baselines evaluated ({time.time() - t0:.0f} s)")

    for name, kw in VARIANTS:
        cfg = FusionCfg(**kw)
        f3, f2, nm, nl = {}, {}, 0, 0
        for f in frames:
            a3, a2, info = fuse_frame(lid[f], cam[f], cfg)
            f3[f], f2[f] = a3, a2
            nm, nl = nm + info["n_matched"], nl + info["n_lidar"]
        r2 = evaluate(frames, a.gt_root, dets=f2, metrics=("bbox",), bands=("all", ">40m"))
        r3 = evaluate(frames, a.gt_root, dets=f3, metrics=("bev", "3d"), bands=("all",))
        rows.append({"variant": name, **{f"2D {c}": ap(r2, c, "bbox") for c in CLS},
                     "2D Car >40m": ap(r2, "Car", "bbox", ">40m"),
                     **{f"3D {c}": ap(r3, c, "3d") for c in CLS}, **{f"BEV {c}": ap(r3, c, "bev") for c in CLS},
                     "matched %": 100 * nm / max(nl, 1), "config": json.dumps(cfg.to_dict())})
        print(f"  {name:<34} done ({time.time() - t0:.0f} s)")

    df = pd.DataFrame(rows).set_index("variant")
    df["2D mean"] = df[[f"2D {c}" for c in CLS]].mean(axis=1)
    df["3D mean"] = df[[f"3D {c}" for c in CLS]].mean(axis=1)
    df.to_csv(a.out / "rules.csv")
    show = df.drop(columns=["config"]).round(2)
    cols2 = [f"2D {c}" for c in CLS] + ["2D Car >40m", "2D mean"]
    cols3 = [f"3D {c}" for c in CLS] + ["3D mean"] + [f"BEV {c}" for c in CLS] + ["matched %"]
    text = ["# Step 6A — fusion rules (KITTI moderate, AP|R40; fused2d in 2D, fused3d in 3D/BEV)\n",
            "## fused2d vs camera (2D image AP)\n", md(show[cols2]),
            "\n## fused3d vs LiDAR (3D / BEV AP)\n", md(show[cols3]),
            "\nEach row changes one rule relative to 'default (Step 4)' (last two rows combine two changes)."]
    (a.out / "rules.md").write_text("\n".join(text) + "\n")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nfused2d vs camera (2D AP)")
        print(show[cols2])
        print("\nfused3d vs LiDAR (3D / BEV AP)")
        print(show[cols3])
    print("\nwrote", a.out / "rules.md")


if __name__ == "__main__":
    main()
