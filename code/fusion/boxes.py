"""Box conversions and overlap measures shared by the baselines, fusion and evaluation.

OpenPCDet LiDAR box   : [x, y, z, dx, dy, dz, heading]  centre of the box, LiDAR frame,
                        dx = length (along heading), dy = width, dz = height, heading about +z
KITTI camera box      : location = BOTTOM centre in rectified camera, (h, w, l), rotation_y about +y (down)

Conversion (same as pcdet.utils.box_utils.boxes3d_lidar_to_kitti_camera):
    bottom centre (LiDAR)  = centre - [0, 0, dz/2]
    location               = velo_to_rect(bottom centre)
    rotation_y             = -heading - pi/2
    alpha                  = -atan2(-y, x) + rotation_y
"""
from __future__ import annotations

import numpy as np

from fusion.calib import box3d_corners, projected_box2d, rect_to_img, rect_to_velo, velo_to_rect
from fusion.kitti_io import Calib, Object3D


# --------------------------------------------------------------------------- FOV
def fov_mask(pts_velo: np.ndarray, calib: Calib, img_shape) -> np.ndarray:
    """Points in front of camera 2 that project inside the image (OpenPCDet's FOV_POINTS_ONLY)."""
    rect = velo_to_rect(pts_velo[:, :3], calib)
    uv, depth = rect_to_img(rect, calib)
    h, w = img_shape[:2]
    return (depth >= 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


# --------------------------------------------------------------------------- LiDAR <-> KITTI camera
def lidar_boxes_to_objects(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, class_names,
                           calib: Calib, img_shape) -> list[Object3D]:
    """OpenPCDet predictions (labels 1-based into class_names) -> KITTI Object3D list.

    Boxes whose projection does not reach the image are dropped (they cannot be compared
    with camera detections or evaluated in 2D).
    """
    out = []
    if len(boxes) == 0:
        return out
    bottom = boxes[:, :3].astype(np.float64).copy()
    bottom[:, 2] -= boxes[:, 5] / 2
    loc = velo_to_rect(bottom, calib)
    ry = -boxes[:, 6] - np.pi / 2
    alpha = -np.arctan2(-boxes[:, 1], boxes[:, 0]) + ry
    for i in range(len(boxes)):
        o = Object3D(type=class_names[int(labels[i]) - 1], truncation=-1.0, occlusion=-1, alpha=float(alpha[i]),
                     bbox=np.zeros(4), h=float(boxes[i, 5]), w=float(boxes[i, 4]), l=float(boxes[i, 3]),
                     loc=loc[i], ry=float(_wrap(ry[i])), score=float(scores[i]))
        b = projected_box2d(o, calib, img_shape)
        if b is None:
            continue
        o.bbox = b
        out.append(o)
    return out


def objects_to_lidar_boxes(objs: list[Object3D], calib: Calib) -> np.ndarray:
    """Inverse: KITTI camera boxes -> (N,7) OpenPCDet LiDAR boxes."""
    if not objs:
        return np.zeros((0, 7))
    bottom = rect_to_velo(np.array([o.loc for o in objs]), calib)
    h = np.array([o.h for o in objs])
    centre = bottom + np.c_[np.zeros_like(h), np.zeros_like(h), h / 2]
    heading = np.array([_wrap(-o.ry - np.pi / 2) for o in objs])
    return np.c_[centre, [o.l for o in objs], [o.w for o in objs], h, heading]


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------- overlaps
def iou2d_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,4) x (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def ioa2d_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over area of a (used for DontCare regions)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return ix * iy / np.maximum(area_a[:, None], 1e-9)


def _bev_polygon(o: Object3D):
    from shapely.geometry import Polygon

    c = box3d_corners(o)[:4]          # bottom face, (x, z) is the ground plane
    return Polygon(c[:, [0, 2]])


def iou3d_matrix(dets: list[Object3D], gts: list[Object3D], bev_only: bool = False) -> np.ndarray:
    """Rotated BEV IoU (bev_only) or 3D IoU (BEV intersection x height overlap)."""
    m = np.zeros((len(dets), len(gts)))
    if not dets or not gts:
        return m
    pd_ = [_bev_polygon(d) for d in dets]
    pg = [_bev_polygon(g) for g in gts]
    for i, (d, p) in enumerate(zip(dets, pd_)):
        for j, (g, q) in enumerate(zip(gts, pg)):
            if np.hypot(*(d.loc[[0, 2]] - g.loc[[0, 2]])) > (max(d.l, d.w) + max(g.l, g.w)):
                continue  # far apart, no overlap
            inter = p.intersection(q).area
            if inter <= 0:
                continue
            if bev_only:
                m[i, j] = inter / (p.area + q.area - inter)
            else:
                # y points down: box spans [loc_y - h, loc_y]
                oh = max(0.0, min(d.loc[1], g.loc[1]) - max(d.loc[1] - d.h, g.loc[1] - g.h))
                vi = inter * oh
                m[i, j] = vi / (p.area * d.h + q.area * g.h - vi)
    return m


# --------------------------------------------------------------------------- camera-only range
CAM_HEIGHT_M = 1.65  # KITTI camera height above the road


def ground_plane_distance(box2d: np.ndarray, calib: Calib) -> float:
    """Approximate range of a 2D detection from its bottom edge, assuming a flat road.

    z = fy * camera_height / (v_bottom - cy); used only to put camera-only detections into
    distance bands. Returns inf when the bottom edge is at/above the horizon.
    """
    fx, fy, cx, cy = calib.P2[0, 0], calib.P2[1, 1], calib.P2[0, 2], calib.P2[1, 2]
    dv = box2d[3] - cy
    if dv <= 1.0:
        return float("inf")
    z = fy * CAM_HEIGHT_M / dv
    x = ((box2d[0] + box2d[2]) / 2 - cx) * z / fx
    return float(np.hypot(x, z))


def object_distance(o: Object3D, calib: Calib) -> float:
    return o.distance if o.has_3d else ground_plane_distance(o.bbox, calib)
