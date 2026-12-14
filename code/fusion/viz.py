"""Drawing helpers shared by all steps (projection, baselines, fusion figures, demo video).

All functions draw on BGR uint8 images (OpenCV convention) and return the image.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion.calib import BOX_EDGES, FRONT_FACE, project_box3d
from fusion.kitti_io import Calib, Object3D

CLASS_COLORS = {  # BGR
    "Car": (60, 220, 60), "Van": (60, 160, 60), "Truck": (40, 120, 40),
    "Pedestrian": (230, 60, 230), "Person_sitting": (160, 40, 160),
    "Cyclist": (0, 215, 255), "Tram": (120, 120, 120), "Misc": (160, 160, 160),
}


def depth_lut(cmap: str = "turbo_r") -> np.ndarray:
    """256x3 BGR lookup table (near = red, far = blue with turbo_r)."""
    import matplotlib

    rgb = (matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return rgb[:, ::-1].copy()


_LUT = None


def depth_colors(depth: np.ndarray, max_depth: float = 70.0) -> np.ndarray:
    global _LUT
    if _LUT is None:
        _LUT = depth_lut()
    idx = np.clip(depth / max_depth * 255, 0, 255).astype(int)
    return _LUT[idx]


def draw_points(img: np.ndarray, uv: np.ndarray, depth: np.ndarray, max_depth: float = 70.0,
                radius: int = 1) -> np.ndarray:
    """Draw projected points coloured by depth; far points first so near ones stay on top."""
    order = np.argsort(-depth)
    cols = depth_colors(depth[order], max_depth)
    for (u, v), c in zip(uv[order].astype(int), cols):
        cv2.circle(img, (int(u), int(v)), radius, tuple(int(x) for x in c), -1, lineType=cv2.LINE_AA)
    return img


def draw_box3d(img: np.ndarray, obj: Object3D, calib: Calib, color=None, thickness: int = 2) -> np.ndarray:
    uv, ok = project_box3d(obj, calib)
    if not ok:  # box crosses the image plane; skip rather than draw mirrored lines
        return img
    color = color or CLASS_COLORS.get(obj.type, (255, 255, 255))
    p = uv.astype(int)
    for i, j in BOX_EDGES:
        cv2.line(img, tuple(p[i]), tuple(p[j]), color, thickness, cv2.LINE_AA)
    # mark the heading (front face) with a cross
    f = p[FRONT_FACE]
    cv2.line(img, tuple(f[0]), tuple(f[2]), color, 1, cv2.LINE_AA)
    cv2.line(img, tuple(f[1]), tuple(f[3]), color, 1, cv2.LINE_AA)
    return img


def draw_box2d(img: np.ndarray, box, color=(255, 255, 255), thickness: int = 1, label: str | None = None) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if label:
        put_label(img, label, (x1, max(y1 - 4, 10)), color)
    return img


def put_label(img, text, org, color=(255, 255, 255), scale: float = 0.45):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - 3), (x + w + 2, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img


def title_bar(img: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    bar = np.zeros((height, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (8, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def depth_colorbar(width: int, max_depth: float = 70.0, height: int = 34, step: int = 10) -> np.ndarray:
    bar = np.zeros((height, width, 3), np.uint8)
    x0, x1 = 60, width - 20
    grad = depth_colors(np.linspace(0, max_depth, x1 - x0), max_depth)
    bar[4:16, x0:x1] = grad[None, :, :]
    cv2.putText(bar, "depth", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for d in range(0, int(max_depth) + 1, step):
        x = int(x0 + d / max_depth * (x1 - x0 - 1))
        cv2.line(bar, (x, 16), (x, 20), (255, 255, 255), 1)
        cv2.putText(bar, f"{d}m", (x - 10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return bar
