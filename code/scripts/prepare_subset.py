#!/usr/bin/env python3
"""Step 1: build the fusion evaluation subset from KITTI 3D object 'training'.

Every frame in the subset is guaranteed to have image_2 + velodyne + calib + label_2.
Optionally removes frames your Project 1 YOLO model was trained on, so the camera
baseline is not evaluated on its own training images.

Examples
--------
# Reuse your Project 2 frame list (one 6-digit id per line):
python scripts/prepare_subset.py --kitti-root /data/kitti/training \
    --frames project2_frames.txt --out data/fusion_subset

# Or sample 500 frames from the OpenPCDet val split, excluding YOLO training images:
python scripts/prepare_subset.py --kitti-root /data/kitti/training \
    --split-file /data/kitti/ImageSets/val.txt --num 500 \
    --exclude-yolo-train /path/to/yolo_dataset/images/train \
    --out data/fusion_subset
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.kitti_io import SUBDIRS, distance_band, frame_path, load_labels, read_frame_list  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")


def stems_from(path: Path) -> set[str]:
    """Frame ids from a txt list or from a folder of images/labels."""
    if path.is_dir():
        return {p.stem for p in path.iterdir() if p.is_file()}
    return set(read_frame_list(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti-root", required=True, type=Path,
                    help="KITTI 'training' folder containing image_2/, velodyne/, calib/, label_2/")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", type=Path, help="txt list of frame ids (e.g. your Project 2 subset)")
    src.add_argument("--split-file", type=Path, help="e.g. ImageSets/val.txt; sample from it with --num")
    ap.add_argument("--num", type=int, default=None, help="frames to sample from --split-file (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-yolo-train", type=Path, default=None,
                    help="folder or txt list of frames the YOLO model trained on; these are dropped")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    args = ap.parse_args()

    frames = read_frame_list(args.frames or args.split_file)
    frames = [f"{int(f):06d}" for f in frames]
    print(f"candidate frames: {len(frames)}")

    if args.exclude_yolo_train:
        yolo_train = {f"{int(s):06d}" for s in stems_from(args.exclude_yolo_train) if s.isdigit()}
        overlap = [f for f in frames if f in yolo_train]
        print(f"overlap with YOLO training set: {len(overlap)} frames -> dropped")
        frames = [f for f in frames if f not in yolo_train]

    # keep only frames where all four modalities exist
    complete, missing = [], Counter()
    for f in frames:
        miss = [k for k in SUBDIRS if not frame_path(args.kitti_root, k, f).exists()]
        if miss:
            missing.update(miss)
        else:
            complete.append(f)
    if missing:
        print(f"WARNING dropped frames with missing files: {dict(missing)}")

    if args.split_file and args.num and args.num < len(complete):
        random.Random(args.seed).shuffle(complete)
        complete = sorted(complete[: args.num])
    if not complete:
        sys.exit("no usable frames — check --kitti-root")

    # materialise subset
    for kind, (sub, _) in SUBDIRS.items():
        (args.out / "training" / sub).mkdir(parents=True, exist_ok=True)
    for f in complete:
        for kind in SUBDIRS:
            s = frame_path(args.kitti_root, kind, f).resolve()
            d = frame_path(args.out / "training", kind, f)
            if d.exists() or d.is_symlink():
                d.unlink()
            shutil.copy2(s, d) if args.copy else os.symlink(s, d)
    (args.out / "ImageSets").mkdir(exist_ok=True)
    (args.out / "ImageSets" / "fusion.txt").write_text("\n".join(complete) + "\n")

    # statistics for the report (dataset section) — and to see if far bands have enough objects
    stats: dict[str, Counter] = {c: Counter() for c in CLASSES}
    for f in complete:
        for o in load_labels(frame_path(args.kitti_root, "label", f)):
            if o.type in stats:
                stats[o.type][distance_band(o.distance)] += 1
    summary = {
        "num_frames": len(complete),
        "source": str(args.frames or args.split_file),
        "excluded_yolo_train": bool(args.exclude_yolo_train),
        "objects_by_class_and_distance": {c: dict(v) for c, v in stats.items()},
    }
    (args.out / "subset_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nsubset written to {args.out}  ({len(complete)} frames, "
          f"{'copied' if args.copy else 'symlinked'})")
    print(f"{'class':<12}{'0-20m':>8}{'20-40m':>8}{'>40m':>8}")
    for c in CLASSES:
        s = stats[c]
        print(f"{c:<12}{s['0-20m']:>8}{s['20-40m']:>8}{s['>40m']:>8}")


if __name__ == "__main__":
    main()
