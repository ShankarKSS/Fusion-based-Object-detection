#!/usr/bin/env python3
"""Step 5 analysis (separate file): where fusion corrects single-sensor errors and where it adds new ones.

Each method is taken at its own operating point (the best-F1 score threshold per class from
Step 4's results.csv, or --score). Objects are matched in 2D with the evaluator's rules
(KITTI moderate care objects, IoU 0.7 Car / 0.5 Ped / 0.5 Cyc, Van & Person_sitting ignored,
DontCare regions and < 25 px detections ignored).

Outputs in --out:
  coverage.csv / .md     per class x distance band: objects found by camera only, LiDAR only,
                         both, neither  -> where each sensor dominates
  pairs.csv / .md        per (single sensor -> fused) pair, class, band:
                         recovered  objects the sensor missed but fusion found
                         lost       objects the sensor found but fusion missed
                         FP removed / FP introduced (false positives present in only one of the two)
  examples.json          frame ids for each case (ranked by how many objects are involved),
                         to render figures with visualize_dets.py

python scripts/fusion_error_analysis.py --gt-root <subset>/training --frames <ids.txt> \
    --camera outputs/step3/camera --lidar outputs/step3/lidar \
    --fused2d outputs/step4/fused2d --fused3d outputs/step4/fused3d \
    --results outputs/step4/eval/results.csv --out outputs/step5
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.boxes import ioa2d_matrix, iou2d_matrix, object_distance  # noqa: E402
from fusion.evaluation import BANDS, CLASS_CFG, DIFFICULTY  # noqa: E402
from fusion.kitti_io import distance_band, frame_path, load_labels, read_calib, read_frame_list  # noqa: E402

MIN_H, MAX_OCC, MAX_TRUNC = DIFFICULTY["moderate"]


def outcomes(gts, dets, cls, score_thr, cal, dontcare):
    """Greedy matching for one class at one score threshold.

    Returns (care_idx, hit) for care GTs (hit[k] True if detected) and the list of FP detections.
    """
    thr, neighbours = CLASS_CFG[cls]
    rel = [k for k, g in enumerate(gts) if g.type == cls or g.type in neighbours]
    care = {k for k in rel if gts[k].type == cls and (gts[k].bbox[3] - gts[k].bbox[1]) >= MIN_H
            and gts[k].occlusion <= MAX_OCC and gts[k].truncation <= MAX_TRUNC}
    ds = sorted([d for d in dets if d.type == cls and d.score >= score_thr], key=lambda d: -d.score)
    iou = iou2d_matrix(np.array([d.bbox for d in ds]).reshape(-1, 4), np.array([gts[k].bbox for k in rel]).reshape(-1, 4))
    in_dc = (ioa2d_matrix(np.array([d.bbox for d in ds]).reshape(-1, 4), dontcare) > 0.5).any(1) \
        if len(dontcare) and ds else np.zeros(len(ds), bool)
    matched, hit, fps = set(), set(), []
    for i, d in enumerate(ds):
        cand = [m for m in np.argsort(-iou[i]) if iou[i, m] >= thr and rel[m] not in matched] if rel else []
        if cand:
            care_c = [m for m in cand if rel[m] in care]
            m = care_c[0] if care_c else cand[0]
            matched.add(rel[m])
            if rel[m] in care:
                hit.add(rel[m])
            continue
        if (d.bbox[3] - d.bbox[1]) < MIN_H or in_dc[i]:
            continue
        fps.append(d)
    return sorted(care), hit, fps


def thresholds(results_csv: Path | None, method: str, default: float):
    if results_csv is None or not results_csv.exists():
        return {c: default for c in CLASS_CFG}
    r = pd.read_csv(results_csv)
    r = r[(r.method == method) & (r.metric == "bbox") & (r.band == "all")]
    out = {}
    for c in CLASS_CFG:
        v = r[r.cls == c].thr_bestF1
        out[c] = float(v.iloc[0]) if len(v) and pd.notna(v.iloc[0]) else default
    return out


def same_fp(d, others) -> bool:
    if not others:
        return False
    return bool((iou2d_matrix(np.array([d.bbox]), np.array([o.bbox for o in others])) >= 0.5).any())


def md(df):
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    for m in ("camera", "lidar", "fused2d", "fused3d"):
        ap.add_argument(f"--{m}", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=None, help="Step 4 eval results.csv (best-F1 thresholds)")
    ap.add_argument("--score", type=float, default=0.5, help="threshold if --results is not given")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    methods = {m: getattr(a, m) for m in ("camera", "lidar", "fused2d", "fused3d")}
    thr = {m: thresholds(a.results, m, a.score) for m in methods}
    print("operating thresholds (best F1, 2D):")
    for m, t in thr.items():
        print(f"  {m:<8} " + "  ".join(f"{c} {v:.2f}" for c, v in t.items()))

    pairs = [("camera", "fused2d"), ("lidar", "fused3d"), ("lidar", "fused2d"), ("camera", "fused3d")]
    cov = Counter()                       # (cls, band, who)
    pc = Counter()                        # (pair, cls, band, kind)
    ex = defaultdict(Counter)             # kind -> frame -> count

    for fid in read_frame_list(a.frames):
        cal = read_calib(frame_path(a.gt_root, "calib", fid))
        gts = load_labels(frame_path(a.gt_root, "label", fid), drop_dontcare=False)
        dontcare = np.array([g.bbox for g in gts if g.type == "DontCare"]).reshape(-1, 4)
        dets = {m: load_labels(p / "data" / f"{fid}.txt") for m, p in methods.items()}
        for c in CLASS_CFG:
            res = {m: outcomes(gts, dets[m], c, thr[m][c], cal, dontcare) for m in methods}
            care = res["camera"][0]
            for k in care:
                band = distance_band(gts[k].distance)
                cam, lid = k in res["camera"][1], k in res["lidar"][1]
                who = "both" if cam and lid else "camera only" if cam else "LiDAR only" if lid else "neither"
                cov[(c, band, who)] += 1
                if who != "both":
                    ex[f"{c}: {who}"][fid] += 1
            for base, fused in pairs:
                tag = f"{base} -> {fused}"
                for k in care:
                    band = distance_band(gts[k].distance)
                    b, f = k in res[base][1], k in res[fused][1]
                    if not b and f:
                        pc[(tag, c, band, "recovered")] += 1
                        ex[f"{tag}: recovered"][fid] += 1
                    if b and not f:
                        pc[(tag, c, band, "lost")] += 1
                        ex[f"{tag}: lost"][fid] += 1
                bfp, ffp = res[base][2], res[fused][2]
                for d in bfp:
                    if not same_fp(d, ffp):
                        pc[(tag, c, distance_band(object_distance(d, cal)), "FP removed")] += 1
                        ex[f"{tag}: FP removed"][fid] += 1
                for d in ffp:
                    if not same_fp(d, bfp):
                        pc[(tag, c, distance_band(object_distance(d, cal)), "FP introduced")] += 1
                        ex[f"{tag}: FP introduced"][fid] += 1

    bands = [b for b in BANDS if b != "all"]
    cv = pd.DataFrame([dict(cls=c, band=b, who=w, n=n) for (c, b, w), n in cov.items()])
    cv = cv.pivot_table(index=["cls", "band"], columns="who", values="n", fill_value=0, aggfunc="sum")
    cv = cv.reindex(columns=[w for w in ("both", "camera only", "LiDAR only", "neither") if w in cv.columns])
    cv = cv.reindex(pd.MultiIndex.from_product([list(CLASS_CFG), bands], names=["cls", "band"])).fillna(0).astype(int)
    tot = cv.sum(axis=1).replace(0, np.nan)
    cv_pct = (100 * cv.div(tot, axis=0)).round(1)
    cv.to_csv(a.out / "coverage.csv")

    pr = pd.DataFrame([dict(pair=p, cls=c, band=b, kind=k, n=n) for (p, c, b, k), n in pc.items()])
    pr = pr.pivot_table(index=["pair", "cls", "band"], columns="kind", values="n", fill_value=0, aggfunc="sum")
    pr = pr.reindex(columns=[k for k in ("recovered", "lost", "FP removed", "FP introduced") if k in pr.columns])
    if {"recovered", "lost"} <= set(pr.columns):
        pr["net objects"] = pr["recovered"] - pr["lost"]
    if {"FP removed", "FP introduced"} <= set(pr.columns):
        pr["net FP"] = pr["FP introduced"] - pr["FP removed"]
    pr.to_csv(a.out / "pairs.csv")

    examples = {k: [f for f, _ in v.most_common(8)] for k, v in sorted(ex.items())}
    (a.out / "examples.json").write_text(json.dumps(examples, indent=1))

    thr_tab = pd.DataFrame(thr).T.round(2)
    text = ["# Step 5 — where fusion helps and where it hurts (2D matching, KITTI moderate)\n",
            "Operating points (best-F1 score threshold per method and class):\n", md(thr_tab),
            "\n## Which sensor finds each object (count, then % of objects in that band)\n", md(cv), "\n", md(cv_pct),
            "\n## Single sensor -> fused: objects recovered / lost, false positives removed / introduced\n", md(pr)]
    (a.out / "step5.md").write_text("\n".join(text) + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
        print("\nWhich sensor finds each object (% per band)")
        print(cv_pct)
        print("\nSingle sensor -> fused")
        print(pr)
    print("\nexample frames per case ->", a.out / "examples.json")
    for k in ("lidar -> fused3d: FP removed", "lidar -> fused3d: lost", "camera -> fused2d: recovered",
              "camera -> fused2d: FP introduced"):
        if k in examples:
            print(f"  {k:<36} {' '.join(examples[k][:4])}")


if __name__ == "__main__":
    main()
