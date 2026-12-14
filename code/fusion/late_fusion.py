"""Step 4: late fusion of camera (2D) and LiDAR (3D) detections — CLOCs-style, training-free.

Level: LATE fusion — each sensor runs its own detector; only their outputs are combined.

1. Association in the image: every LiDAR 3D box is projected to a 2D box (done in Step 3);
   LiDAR and camera boxes of compatible classes are matched one-to-one, greedily by 2D IoU.
   Class-specific IoU thresholds, from the Step 2 finding that a projected 3D box overlaps the
   tight 2D box much less for pedestrians (median IoU 0.67) than for cars/cyclists (0.97):
       Car 0.5, Pedestrian 0.3, Cyclist 0.4
2. Scores: matched pairs get a combined score (default noisy-OR 1-(1-s_L)(1-s_C): two
   independent sensors agreeing is stronger evidence than either alone); unmatched
   detections are kept but down-weighted (keep="all"), or dropped (keep="matched").
3. Two outputs:
   fused3d  LiDAR 3D boxes with fused scores        -> compare with LiDAR in BEV/3D (and 2D)
   fused2d  union in the image: matched -> camera box (tighter 2D), unmatched camera and
            LiDAR boxes kept with down-weighted scores -> compare with the camera in 2D

All parameters are fixed a priori (not tuned on the evaluation frames); Step 6 sweeps them
as an ablation.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np

from fusion.boxes import iou2d_matrix
from fusion.kitti_io import Object3D

CLASSES = ("Car", "Pedestrian", "Cyclist")
# camera labels that may confirm a LiDAR class (KITTI treats Van / Person_sitting as neighbours)
COMPAT = {"Car": {"Car", "Van"}, "Pedestrian": {"Pedestrian", "Person_sitting"}, "Cyclist": {"Cyclist"}}


@dataclass
class FusionCfg:
    iou: dict = field(default_factory=lambda: {"Car": 0.5, "Pedestrian": 0.3, "Cyclist": 0.4})
    score: str = "noisy_or"          # noisy_or | avg | max | lidar | camera
    keep: str = "all"                # all | matched
    lidar_unmatched: float = 0.5     # score multiplier for LiDAR boxes without camera support
    camera_unmatched: float = 0.6    # score multiplier for camera boxes without LiDAR support
    cam_min_score: float = 0.05      # camera boxes below this cannot confirm a LiDAR box
    cross_person: bool = False       # let camera Pedestrian confirm LiDAR Cyclist and vice versa (rider vs bike)

    def to_dict(self):
        return asdict(self)


def combine(sl: float, sc: float, mode: str) -> float:
    if mode == "noisy_or":
        return 1.0 - (1.0 - sl) * (1.0 - sc)
    if mode == "avg":
        return 0.5 * (sl + sc)
    if mode == "max":
        return max(sl, sc)
    if mode == "lidar":
        return sl
    if mode == "camera":
        return sc
    raise ValueError(mode)


def associate(lidar: list[Object3D], camera: list[Object3D], cfg: FusionCfg):
    """One-to-one greedy matching by 2D IoU within compatible classes.

    Returns {lidar_index: (camera_index, iou)}.
    """
    pairs = {}
    used_c = set()
    for c in CLASSES:
        li = [i for i, d in enumerate(lidar) if d.type == c]
        ok = COMPAT[c] | ({"Pedestrian", "Person_sitting", "Cyclist"} if cfg.cross_person and c != "Car" else set())
        ci = [j for j, d in enumerate(camera) if d.type in ok and d.score >= cfg.cam_min_score]
        if not li or not ci:
            continue
        iou = iou2d_matrix(np.array([lidar[i].bbox for i in li]), np.array([camera[j].bbox for j in ci]))
        order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
        used_l = set()
        for a, b in order:
            if iou[a, b] < cfg.iou[c]:
                break
            i, j = li[a], ci[b]
            if i in used_l or j in used_c:
                continue
            pairs[i] = (j, float(iou[a, b]))
            used_l.add(i)
            used_c.add(j)
    return pairs


def fuse_frame(lidar: list[Object3D], camera: list[Object3D], cfg: FusionCfg):
    """Returns (fused3d, fused2d, info) for one frame."""
    lidar = [d for d in lidar if d.type in CLASSES]
    pairs = associate(lidar, camera, cfg)
    matched_c = {j for j, _ in pairs.values()}

    fused3d, fused2d = [], []
    for i, d in enumerate(lidar):
        if i in pairs:
            j, _ = pairs[i]
            s = combine(d.score, camera[j].score, cfg.score)
            o3 = copy.deepcopy(d)
            o3.score = s
            fused3d.append(o3)
            o2 = _as_2d(camera[j], d.type, s)            # camera box is the tighter 2D box
            fused2d.append(o2)
        elif cfg.keep == "all":
            o3 = copy.deepcopy(d)
            o3.score = d.score * cfg.lidar_unmatched
            fused3d.append(o3)
            fused2d.append(_as_2d(d, d.type, o3.score))
    if cfg.keep == "all":
        for j, c in enumerate(camera):
            if j in matched_c:
                continue
            if c.type not in CLASSES:                     # Van / Truck / Misc etc. stay out of the output
                continue
            fused2d.append(_as_2d(c, c.type, c.score * cfg.camera_unmatched))
    info = dict(n_lidar=len(lidar), n_camera=len(camera), n_matched=len(pairs))
    return fused3d, fused2d, info


def _as_2d(src: Object3D, cls: str, score: float) -> Object3D:
    return Object3D(type=cls, truncation=-1.0, occlusion=-1, alpha=-10.0, bbox=np.asarray(src.bbox, float).copy(),
                    h=-1, w=-1, l=-1, loc=np.array([-1000.0, -1000.0, -1000.0]), ry=-10.0, score=float(score))
