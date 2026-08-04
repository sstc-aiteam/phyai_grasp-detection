"""Crop + pseudo-label a new batch of raw frames and append them to data/.

For a new raw-frame directory (e.g. image_src-2/, image_src-3/, ...) that
was captured with the same fixed camera as image_src/:

  1. Crop each frame with the existing static ROI box (data/roi_calib.json)
     -- reused as-is, never recalibrated, as long as resolution matches
     (see crop_roi.py's docstring for why a per-batch recalibration would
     be the wrong move).
  2. Classify each crop with a trained model to get a predicted label,
     since there's no automatic grasp-success signal (same reason
     data/labels.csv is hand-labeled for the original set).
  3. Save crops into data/roi_crops/ and append filename,label rows to
     data/labels.csv.
  4. Re-run make_dataset.py to rebuild data/classify/{train,val} from the
     updated labels.csv + roi_crops, so the new data actually lands in
     the training set.

Predicted labels are pseudo-labels, not verified ground truth -- spot
check low-confidence predictions (printed at the end) and fix any wrong
rows in data/labels.csv before training, same as for hand labels.

Usage:
    python scripts/append_dataset.py image_src-2
    python scripts/append_dataset.py image_src-2 --model runs/classify/grasp_success/weights/best.pt
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Directory of new raw frames to add")
    parser.add_argument("--model", type=Path, default=Path("runs/classify/grasp_success_yolo26n/weights/best.pt"))
    parser.add_argument("--roi-json", type=Path, default=Path("data/roi_calib.json"))
    parser.add_argument("--crops-dst", type=Path, default=Path("data/roi_crops"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/classify"), help="Passed through to make_dataset.py")
    parser.add_argument("--conf-flag", type=float, default=0.8, help="Flag predictions below this confidence for review")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model weights not found: {args.model}")
    roi = __import__("json").loads(args.roi_json.read_text())

    files = sorted(args.src.glob("*.png"))
    if not files:
        raise SystemExit(f"No .png files found in {args.src}")

    existing_rows = []
    existing_names = set()
    if args.labels.exists():
        with args.labels.open() as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)
            existing_names = {r["filename"] for r in existing_rows}

    args.crops_dst.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(args.model))

    new_rows = []
    low_conf = []
    skipped = []
    for f in files:
        if f.name in existing_names:
            skipped.append(f.name)
            continue
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        if w != roi["img_w"] or h != roi["img_h"]:
            skipped.append(f.name)
            print(f"skipping {f.name}: resolution {w}x{h} != calibrated {roi['img_w']}x{roi['img_h']}")
            continue

        crop = img[:, roi["x_start"] : roi["x_end"]]
        cv2.imwrite(str(args.crops_dst / f.name), crop)

        result = model.predict(source=crop, verbose=False)[0]
        top1 = int(result.probs.top1)
        conf = float(result.probs.top1conf)
        label = result.names[top1]

        new_rows.append({"filename": f.name, "label": label})
        if conf < args.conf_flag:
            low_conf.append((f.name, label, conf))

    with args.labels.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(existing_rows + new_rows)

    counts: dict[str, int] = {}
    for row in new_rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1

    print(f"\nadded {len(new_rows)} new rows to {args.labels}: {counts}")
    if skipped:
        print(f"skipped {len(skipped)} files (already labeled or resolution mismatch)")
    if low_conf:
        print(f"\n{len(low_conf)} predictions below conf={args.conf_flag} -- spot check these:")
        for name, label, conf in low_conf:
            print(f"  {name}: {label} ({conf:.3f})")

    make_dataset = Path(__file__).parent / "make_dataset.py"
    subprocess.run(
        [
            sys.executable,
            str(make_dataset),
            "--crops",
            str(args.crops_dst),
            "--labels",
            str(args.labels),
            "--out",
            str(args.out),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
