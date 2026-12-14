"""Step 2: KITTI calibration chain, projection and 3D-box geometry.

Transformation chain for a LiDAR point X_velo = [x, y, z, 1]^T to a pixel in image_2:

    X_cam0 = Tr_velo_to_cam · X_velo        (4x4 rigid: LiDAR -> unrectified camera 0)
    X_rect = R0_rect · X_cam0               (4x4 rotation: rectify so all cameras are coplanar)
    [u·w, v·w, w]^T = P2 · X_rect           (3x4 projection: rectified cam0 -> image_2 pixels)
    u = (u·w)/w,  v = (v·w)/w               (perspective divide; w = depth along optical axis)

Combined:  [u·w, v·w, w]^T = P2 · R0_rect · Tr_velo_to_cam · X_velo  =  M · X_velo   (M is 3x4)

P2 contains the intrinsics (f, cx, cy) plus the baseline of camera 2 relative to camera 0
(P2[0,3] = f·b_x), so the same R0/Tr work for every camera.

KITTI 3D labels live in the rectified camera frame: location = bottom-centre of the box,
dims (h, w, l), rotation_y = yaw about the camera y axis (y points down).
"""
from __future__ import annotations

import numpy as np

from fusion.kitti_io import Calib, Object3D


# --------------------------------------------------------------------------- chain
def hom(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)])


def velo_to_img_matrix(calib: Calib) -> np.ndarray:
    """3x4 matrix M = P2 · R0_rect · Tr_velo_to_cam (LiDAR homogeneous -> pixel homogeneous)."""
    return calib.P2 @ calib.velo_to_rect


def velo_to_rect(pts_velo: np.ndarray, calib: Calib) -> np.ndarray:
    """(N,3) LiDAR -> (N,3) rectified camera coordinates."""
    return (calib.velo_to_rect @ hom(pts_velo[:, :3].astype(np.float64)).T).T[:, :3]


def rect_to_velo(pts_rect: np.ndarray, calib: Calib) -> np.ndarray:
    """Inverse of velo_to_rect (used later, e.g. to move camera-frame boxes to LiDAR)."""
    return (np.linalg.inv(calib.velo_to_rect) @ hom(pts_rect.astype(np.float64)).T).T[:, :3]


def rect_to_img(pts_rect: np.ndarray, calib: Calib) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) rectified -> (N,2) pixels and (N,) depth (z in rectified camera)."""
    uvw = (calib.P2 @ hom(pts_rect).T).T
    return uvw[:, :2] / uvw[:, 2:3], pts_rect[:, 2]


def velo_to_img(pts_velo: np.ndarray, calib: Calib, img_shape=None, min_depth: float = 0.1):
    """Project LiDAR points into image_2.

    Returns uv (N,2), depth (N,), mask (N,) where mask = in front of the camera and
    (if img_shape is given) inside the image. Points behind the camera must be masked
    BEFORE using uv: the perspective divide mirrors them into the image.
    """
    rect = velo_to_rect(pts_velo, calib)
    uv, depth = rect_to_img(rect, calib)
    mask = depth > min_depth
    if img_shape is not None:
        h, w = img_shape[:2]
        mask &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, depth, mask


# --------------------------------------------------------------------------- boxes
def roty(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def box3d_corners(obj: Object3D) -> np.ndarray:
    """(8,3) corners in rectified camera coords. Order: 0-3 bottom face, 4-7 top face."""
    l, w, h = obj.l, obj.w, obj.h
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    return (roty(obj.ry) @ np.vstack([x, y, z])).T + obj.loc


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
FRONT_FACE = [0, 1, 5, 4]  # +x side of the box (heading direction)


def project_box3d(obj: Object3D, calib: Calib, min_depth: float = 0.1):
    """(8,2) pixel corners, and whether all corners are in front of the camera."""
    corners = box3d_corners(obj)
    uv, depth = rect_to_img(corners, calib)
    return uv, bool((depth > min_depth).all())


def projected_box2d(obj: Object3D, calib: Calib, img_shape=None):
    """Axis-aligned 2D box enclosing the projected 3D box (clipped to the image), or None."""
    uv, ok = project_box3d(obj, calib)
    if not ok:
        return None
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    if img_shape is not None:
        h, w = img_shape[:2]
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        if x2 <= x1 or y2 <= y1:
            return None
    return np.array([x1, y1, x2, y2])


def points_in_box3d(pts_rect: np.ndarray, obj: Object3D, margin: float = 0.0) -> np.ndarray:
    """Boolean mask of rectified-camera points inside the 3D box (optionally enlarged)."""
    local = (pts_rect - obj.loc) @ roty(obj.ry)          # row-vector form of R^T (p - loc)
    return ((np.abs(local[:, 0]) <= obj.l / 2 + margin)
            & (local[:, 1] <= margin) & (local[:, 1] >= -obj.h - margin)
            & (np.abs(local[:, 2]) <= obj.w / 2 + margin))


def iou2d(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- calibration error (Step 6)
def rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation about LiDAR x (roll), y (pitch), z (yaw), radians."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def perturb_calib(calib: Calib, rot_deg=(0.0, 0.0, 0.0), trans_m=(0.0, 0.0, 0.0)) -> Calib:
    """Return a copy with Tr_velo_to_cam perturbed by a small rigid motion in the LiDAR frame.

    rot_deg = (roll, pitch, yaw) about LiDAR x, y, z; trans_m = (dx, dy, dz) in metres.
    Tr' = Tr · D, so the error is applied to the point before the nominal extrinsic.
    """
    d = np.eye(4)
    d[:3, :3] = rot_xyz(*np.deg2rad(rot_deg))
    d[:3, 3] = trans_m
    tr = (calib.Tr_4x4 @ d)[:3, :4]
    return Calib(P2=calib.P2.copy(), R0_rect=calib.R0_rect.copy(), Tr_velo_to_cam=tr)


def lidar_origin_in_rect(calib: Calib) -> np.ndarray:
    """Position of the LiDAR centre in the rectified camera-0 frame (explains parallax)."""
    return velo_to_rect(np.zeros((1, 3)), calib)[0]


def camera2_origin_in_rect(calib: Calib) -> np.ndarray:
    """Optical centre of camera 2 in the rectified camera-0 frame. P2 = K [I | t]  ->  centre = -K^-1 P2[:,3]."""
    k = calib.P2[:, :3]
    return -np.linalg.solve(k, calib.P2[:, 3])
