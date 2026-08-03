"""Organize cropped ROI images into an Ultralytics YOLO classification dataset.

Reads data/labels.csv (filename,label) and data/roi_crops/ (produced by
crop_roi.py), then writes:

    data/classify/train/<label>/<filename>
    data/classify/val/<label>/<filename>

using a per-class split so both classes are represented in val despite the
small dataset size.

Usage:
    python scripts/make_dataset.py [--crops data/roi_crops] [--labels data/labels.csv]
                                    [--out data/classify] [--val-frac 0.2] [--seed 0]
"""

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def read_labels(labels_csv: Path) -> list[tuple[str, str]]:
    with labels_csv.open() as f:
        reader = csv.DictReader(f)
        return [(row["filename"], row["label"]) for row in reader]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data/roi_crops"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/classify"))
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    entries = read_labels(args.labels)
    by_class: dict[str, list[str]] = defaultdict(list)
    for filename, label in entries:
        by_class[label].append(filename)

    rng = random.Random(args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)

    counts = {}
    for label, filenames in by_class.items():
        filenames = sorted(filenames)
        rng.shuffle(filenames)
        n_val = max(1, round(len(filenames) * args.val_frac))
        val_files = filenames[:n_val]
        train_files = filenames[n_val:]
        counts[label] = (len(train_files), len(val_files))

        for split, split_files in [("train", train_files), ("val", val_files)]:
            split_dir = args.out / split / label
            split_dir.mkdir(parents=True, exist_ok=True)
            for fname in split_files:
                src = args.crops / fname
                if not src.exists():
                    raise SystemExit(f"Missing crop for {fname} (did you run crop_roi.py?)")
                shutil.copy2(src, split_dir / fname)

    for label, (n_train, n_val) in counts.items():
        print(f"{label}: {n_train} train, {n_val} val")


if __name__ == "__main__":
    main()
