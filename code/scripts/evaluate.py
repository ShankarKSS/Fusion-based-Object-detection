#!/usr/bin/env python3
"""Evaluate one or more methods on the same frames with the same rules (fusion/evaluation.py).

python scripts/evaluate.py --gt-root <subset>/training --frames <ids.txt> \
    --method camera=outputs/step3/camera --method lidar=outputs/step3/lidar \
    --metrics bbox bev 3d --out outputs/step3/eval

Each method folder holds data/<id>.txt (KITTI format with score) and optionally timing.csv.
Writes results.csv (long format), results.md (AP tables + P/R + runtime) to --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.evaluation import BANDS, DIFFICULTY, evaluate, runtime_summary  # noqa: E402
from fusion.kitti_io import read_frame_list  # noqa: E402


def md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--method", action="append", required=True, help="name=folder (repeatable)")
    ap.add_argument("--metrics", nargs="+", default=["bbox", "bev", "3d"])
    ap.add_argument("--difficulty", default="moderate", choices=list(DIFFICULTY))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames = read_frame_list(a.frames)

    allres, rt = [], {}
    for spec in a.method:
        name, folder = spec.split("=", 1)
        folder = Path(folder)
        print(f"evaluating {name} ({len(frames)} frames, {a.difficulty}) ...")
        r = evaluate(frames, a.gt_root, folder / "data", metrics=a.metrics, difficulty=a.difficulty)
        r.insert(0, "method", name)
        allres.append(r)
        if (folder / "timing.csv").exists():
            rt[name] = runtime_summary(folder / "timing.csv")
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(a.out / "results.csv", index=False)

    ap_tab = res.pivot_table(index=["cls", "band"], columns=["metric", "method"], values="AP", observed=True).round(2)
    pr = res[res.metric == "bbox"].pivot_table(index=["cls", "band"], columns="method",
                                               values=["P_bestF1", "R_bestF1"], observed=True).round(1)
    ngt = res[res.metric == "bbox"].pivot_table(index=["cls", "band"], columns="method", values="n_gt",
                                                observed=True).iloc[:, :1]
    ngt.columns = ["n_gt (care objects)"]
    text = [f"# Results — {a.difficulty}, {len(frames)} frames, AP|R40\n",
            "## AP by class and distance band (bbox = 2D image, bev / 3d = LiDAR-based)\n", md(ap_tab),
            "\n## Precision / recall at the best-F1 score threshold (2D image matching)\n", md(pr),
            "\n## Care objects per band\n", md(ngt)]
    if rt:
        text += ["\n## Runtime per frame (T4 GPU)\n", md(pd.DataFrame(rt).T.round(2))]
    (a.out / "results.md").write_text("\n".join(text) + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nAP|R40", a.difficulty)
        print(ap_tab)
        print("\nP / R at best F1 (bbox)")
        print(pr)
        if rt:
            print("\nruntime")
            print(pd.DataFrame(rt).T.round(2))
    print("\nwrote", a.out / "results.md")


if __name__ == "__main__":
    main()
