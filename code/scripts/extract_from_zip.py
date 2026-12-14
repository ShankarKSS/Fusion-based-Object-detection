#!/usr/bin/env python3
"""Extract only the frames you need from the official KITTI zips (avoids unpacking 12-29 GB).

Use it to add image_2 + calib to your existing Project 2 subset:

python scripts/extract_from_zip.py --frames project2_frames.txt --out /content/kitti \
    --zips data_object_image_2.zip data_object_calib.zip data_object_label_2.zip
(add data_object_velodyne.zip only if you don't already have the point clouds)

Output keeps KITTI layout: <out>/training/image_2/000123.png, etc.
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.kitti_io import read_frame_list  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True, type=Path)
ap.add_argument("--zips", required=True, nargs="+", type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--split", default="training", choices=["training", "testing"])
a = ap.parse_args()

wanted = {f"{int(f):06d}" for f in read_frame_list(a.frames)}
for zp in a.zips:
    n = 0
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            p = Path(name)
            if p.parts and p.parts[0] == a.split and p.stem in wanted and not name.endswith("/"):
                z.extract(name, a.out)
                n += 1
    print(f"{zp.name}: extracted {n} files (wanted {len(wanted)})")
