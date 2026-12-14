#!/usr/bin/env python3
"""Environment check — run on both the Mac and in Colab. Prints what works and what is missing."""
import importlib
import platform
import sys

PKGS = ["numpy", "scipy", "cv2", "matplotlib", "pandas", "yaml", "tqdm", "shapely",
        "numba", "torch", "ultralytics"]
OPTIONAL = ["pcdet", "spconv"]  # GPU runtime only (OpenPCDet); open3d not used (no display in Colab)


def ver(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "ok")
    except Exception as e:  # noqa: BLE001
        return f"MISSING ({type(e).__name__})"


print(f"python   {sys.version.split()[0]}  on {platform.system()} {platform.machine()}")
for p in PKGS:
    print(f"{p:<12}{ver(p)}")
print("-- OpenPCDet (GPU runtime only) --")
for p in OPTIONAL:
    print(f"{p:<12}{ver(p)}")

try:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\ntorch device: {dev}", end="")
    if dev == "cuda":
        print(f"  ({torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda})", end="")
    print()
except ImportError:
    pass
