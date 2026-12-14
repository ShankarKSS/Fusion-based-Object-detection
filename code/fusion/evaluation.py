"""One evaluator for every method (camera, LiDAR, fused), so all numbers are comparable.

KITTI-style rules (moderate difficulty by default):
  * Care GT: the class itself, 2D height >= 25 px, occlusion <= 1, truncation <= 0.30, and
    inside the distance band being evaluated. Everything else of that class is "ignore".
  * Neighbour classes are ignored, not penalised: Van for Car, Person_sitting for Pedestrian.
  * IoU thresholds: Car 0.7, Pedestrian 0.5, Cyclist 0.5 (bbox = 2D image IoU, bev = rotated
    bird's-eye-view IoU, 3d = 3D IoU).
  * Detections matched to an ignored GT, lower than 25 px, inside DontCare regions, or (for
    distance bands) unmatched and outside the band are ignored, i.e. neither TP nor FP.
  * Detection range: 3D location if available, else a flat-ground estimate from the 2D box bottom.
  * AP uses KITTI's 40 recall positions (AP|R40). Precision/recall are reported at the
    score threshold with the best F1, and at a fixed 0.5 score threshold.
Greedy matching by descending score is used (as in most re-implementations); the official
KITTI devkit numbers can differ by a fraction of a point. scripts/check_eval_official.py
compares the two on the LiDAR baseline.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from fusion.boxes import ioa2d_matrix, iou2d_matrix, iou3d_matrix, object_distance
from fusion.kitti_io import frame_path, load_labels, read_calib

CLASS_CFG = {"Car": (0.7, {"Van"}), "Pedestrian": (0.5, {"Person_sitting"}), "Cyclist": (0.5, set())}
DIFFICULTY = {"easy": (40, 0, 0.15), "moderate": (25, 1, 0.30), "hard": (25, 2, 0.50)}
BANDS = {"all": (0.0, np.inf), "0-20m": (0.0, 20.0), "20-40m": (20.0, 40.0), ">40m": (40.0, np.inf)}


def _in(d, band):
    lo, hi = BANDS[band]
    return lo <= d < hi


_GT_CACHE: dict = {}


def _gt(gt_root: Path, fid: str):
    """Calibration and labels per frame, cached (the sweeps evaluate the same frames many times)."""
    key = (str(gt_root), fid)
    if key not in _GT_CACHE:
        _GT_CACHE[key] = (read_calib(frame_path(gt_root, "calib", fid)),
                          load_labels(frame_path(gt_root, "label", fid), drop_dontcare=False))
    return _GT_CACHE[key]


def ap_r40(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    if n_gt == 0:
        return np.nan, np.array([]), np.array([]), np.array([])
    order = np.argsort(-scores, kind="stable")
    s, tp = scores[order], tps[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    pts = [prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in np.linspace(1 / 40, 1, 40)]
    return 100 * float(np.mean(pts)), prec, rec, s


def evaluate(frames, gt_root: Path, det_dir: Path | None = None, metrics=("bbox",), difficulty: str = "moderate",
             classes=tuple(CLASS_CFG), bands=tuple(BANDS), iou_thr: dict | None = None,
             dets: dict | None = None) -> pd.DataFrame:
    """det_dir: folder of KITTI txt files, or dets: {frame_id: [Object3D]} already in memory."""
    min_h, max_occ, max_trunc = DIFFICULTY[difficulty]
    acc = defaultdict(lambda: {"s": [], "tp": [], "n_gt": 0})

    # a method is evaluated in BEV/3D only if it produces 3D boxes (decided once for the whole run,
    # not per frame: frames without detections must not count as "3D method with zero recall")
    all_dets = dets if dets is not None else {fid: load_labels(Path(det_dir) / f"{fid}.txt") for fid in frames}
    has_3d = any(d.has_3d for ds in all_dets.values() for d in ds)
    metrics = [m for m in metrics if m == "bbox" or has_3d]

    for fid in frames:
        cal, gts_all = _gt(gt_root, fid)
        dets_all = all_dets.get(fid, [])
        dontcare = np.array([g.bbox for g in gts_all if g.type == "DontCare"]).reshape(-1, 4)

        for c in classes:
            thr, neighbours = CLASS_CFG[c]
            if iou_thr and c in iou_thr:
                thr = iou_thr[c]
            gts = [g for g in gts_all if g.type == c or g.type in neighbours]
            dets = sorted([d for d in dets_all if d.type == c], key=lambda d: -d.score)
            g_dist = np.array([g.distance for g in gts])
            g_ok = np.array([g.type == c and (g.bbox[3] - g.bbox[1]) >= min_h and g.occlusion <= max_occ
                             and g.truncation <= max_trunc for g in gts], bool)
            d_dist = np.array([object_distance(d, cal) for d in dets])
            d_h = np.array([d.bbox[3] - d.bbox[1] for d in dets])
            d_box = np.array([d.bbox for d in dets]).reshape(-1, 4)
            in_dc = (ioa2d_matrix(d_box, dontcare) > 0.5).any(1) if len(dontcare) else np.zeros(len(dets), bool)

            for metric in metrics:
                if metric == "bbox":
                    iou = iou2d_matrix(d_box, np.array([g.bbox for g in gts]).reshape(-1, 4))
                else:
                    iou = iou3d_matrix(dets, gts, bev_only=(metric == "bev"))
                for band in bands:
                    care = g_ok & np.array([_in(d, band) for d in g_dist], bool) if len(gts) else np.zeros(0, bool)
                    key = (c, metric, band)
                    acc[key]["n_gt"] += int(care.sum())
                    matched = np.zeros(len(gts), bool)
                    for i in range(len(dets)):
                        cand = np.flatnonzero((iou[i] >= thr) & ~matched) if len(gts) else np.array([], int)
                        if len(cand):
                            cc = cand[care[cand]]
                            j = cc[np.argmax(iou[i, cc])] if len(cc) else cand[np.argmax(iou[i, cand])]
                            matched[j] = True
                            if care[j]:
                                acc[key]["s"].append(dets[i].score)
                                acc[key]["tp"].append(1)
                            continue
                        if d_h[i] < min_h or in_dc[i] or not _in(d_dist[i], band):
                            continue
                        acc[key]["s"].append(dets[i].score)
                        acc[key]["tp"].append(0)

    rows = []
    for (c, metric, band), v in acc.items():
        s, tp = np.array(v["s"]), np.array(v["tp"])
        ap, prec, rec, sc = ap_r40(s, tp, v["n_gt"])
        row = dict(cls=c, metric=metric, band=band, n_gt=v["n_gt"], n_tp=int(tp.sum()), n_fp=int((1 - tp).sum()), AP=ap)
        if len(prec):
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
            k = int(np.argmax(f1))
            row.update(P_bestF1=100 * prec[k], R_bestF1=100 * rec[k], thr_bestF1=float(sc[k]))
            m = sc >= 0.5
            row.update(P_at_0_5=100 * prec[m][-1] if m.any() else np.nan, R_at_0_5=100 * rec[m][-1] if m.any() else 0.0)
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["band"] = pd.Categorical(df.band, list(BANDS), ordered=True)
        df["cls"] = pd.Categorical(df.cls, list(CLASS_CFG), ordered=True)
        df = df.sort_values(["cls", "metric", "band"]).reset_index(drop=True)
    return df


def runtime_summary(timing_csv: Path) -> dict:
    t = pd.read_csv(timing_csv)
    out = {"frames": len(t), "total_median_ms": t.total_ms.median(), "total_p95_ms": t.total_ms.quantile(0.95),
           "FPS_median": 1000 / t.total_ms.median()}
    for col in ("read_ms", "pre_ms", "inf_ms", "post_ms", "fuse_ms"):
        if col in t:
            out[col.replace("_ms", "_median_ms")] = t[col].median()
    return out
