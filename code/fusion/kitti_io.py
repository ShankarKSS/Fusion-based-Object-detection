"""KITTI 3D object detection I/O helpers.

Shared by every later step (projection, baselines, fusion, evaluation).
Coordinate frames used throughout the project:
  velo : LiDAR frame         x forward, y left,  z up
  cam  : rectified camera 2  x right,   y down,  z forward
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUBDIRS = {
    "image": ("image_2", ".png"),
    "velodyne": ("velodyne", ".bin"),
    "calib": ("calib", ".txt"),
    "label": ("label_2", ".txt"),
}


# --------------------------------------------------------------------------- paths
def frame_path(root: str | Path, kind: str, idx: str | int) -> Path:
    """Path of one file for a frame. root = folder that contains image_2/, velodyne/, ..."""
    sub, ext = SUBDIRS[kind]
    return Path(root) / sub / f"{int(idx):06d}{ext}"


def read_frame_list(path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


# --------------------------------------------------------------------------- calib
@dataclass
class Calib:
    P2: np.ndarray               # 3x4 projection, rectified cam0 -> image_2 pixels
    R0_rect: np.ndarray          # 3x3 rectifying rotation
    Tr_velo_to_cam: np.ndarray   # 3x4 rigid transform, LiDAR -> (unrectified) cam0

    @property
    def R0_4x4(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.R0_rect
        return m

    @property
    def Tr_4x4(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :4] = self.Tr_velo_to_cam
        return m

    @property
    def velo_to_rect(self) -> np.ndarray:
        """4x4: LiDAR point -> rectified camera coordinates."""
        return self.R0_4x4 @ self.Tr_4x4


def read_calib(path: str | Path) -> Calib:
    vals: dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        nums = rest.split()
        if nums:
            vals[key.strip()] = np.array(nums, dtype=np.float64)
    return Calib(
        P2=vals["P2"].reshape(3, 4),
        R0_rect=vals["R0_rect"].reshape(3, 3),
        Tr_velo_to_cam=vals["Tr_velo_to_cam"].reshape(3, 4),
    )


# --------------------------------------------------------------------------- sensors
def load_velodyne(path: str | Path) -> np.ndarray:
    """(N, 4) float32: x, y, z, reflectance in the LiDAR frame."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def load_image(path: str | Path) -> np.ndarray:
    """BGR uint8 image (OpenCV convention)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


# --------------------------------------------------------------------------- labels
@dataclass
class Object3D:
    """One line of a KITTI label/prediction file (15 fields, +score for predictions)."""
    type: str
    truncation: float
    occlusion: int
    alpha: float
    bbox: np.ndarray          # 2D box in image_2: x1, y1, x2, y2
    h: float
    w: float
    l: float
    loc: np.ndarray           # x, y, z of bottom-centre in rectified cam frame
    ry: float                 # yaw around cam y-axis
    score: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def has_3d(self) -> bool:
        """False for 2D-only detections (camera), which carry KITTI's dummy 3D fields."""
        return self.h > 0 and self.loc[2] > -100

    @property
    def distance(self) -> float:
        """Ground-plane range from the camera, used for distance bands (3D objects only)."""
        return float(np.hypot(self.loc[0], self.loc[2]))

    def to_line(self, with_score: bool = True) -> str:
        """KITTI label line; 2D-only objects get the standard dummy 3D fields."""
        b = self.bbox
        if self.has_3d:
            geo = (f"{self.h:.4f} {self.w:.4f} {self.l:.4f} "
                   f"{self.loc[0]:.4f} {self.loc[1]:.4f} {self.loc[2]:.4f} {self.ry:.4f}")
        else:
            geo = "-1 -1 -1 -1000 -1000 -1000 -10"
        line = (f"{self.type} {self.truncation:.2f} {int(self.occlusion)} {self.alpha:.4f} "
                f"{b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[3]:.2f} {geo}")
        return line + (f" {self.score:.6f}" if with_score else "")


def parse_label_line(line: str) -> Object3D:
    f = line.split()
    return Object3D(
        type=f[0],
        truncation=float(f[1]),
        occlusion=int(float(f[2])),
        alpha=float(f[3]),
        bbox=np.array(f[4:8], dtype=np.float64),
        h=float(f[8]), w=float(f[9]), l=float(f[10]),
        loc=np.array(f[11:14], dtype=np.float64),
        ry=float(f[14]),
        score=float(f[15]) if len(f) > 15 else 1.0,
    )


def load_labels(path: str | Path, drop_dontcare: bool = True) -> list[Object3D]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    objs = [parse_label_line(l) for l in p.read_text().splitlines() if l.strip()]
    if drop_dontcare:
        objs = [o for o in objs if o.type != "DontCare"]
    return objs


def distance_band(d: float, edges=(20.0, 40.0)) -> str:
    if d < edges[0]:
        return f"0-{edges[0]:.0f}m"
    if d < edges[1]:
        return f"{edges[0]:.0f}-{edges[1]:.0f}m"
    return f">{edges[1]:.0f}m"


def write_labels(path: str | Path, objs: list[Object3D]) -> None:
    """Write detections in KITTI format (one file per frame; empty file = no detections)."""
    Path(path).write_text("".join(o.to_line() + "\n" for o in objs))
