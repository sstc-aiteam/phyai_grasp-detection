"""Crop the gripper ROI out of raw camera frames.

The camera is fixed and always looks up at a two-finger gripper that hangs
roughly in the horizontal center of the frame. Held objects sometimes
occlude a finger, and mirror/cable/shadow clutter in the background is
just as dark as the gripper, so a naive per-frame "find the dark pixels"
crop is unreliable. Instead we:

  1. Build a median image across all frames in image_src -> transient held
     objects mostly wash out while the static gripper structure stays
     sharp.
  2. Detect the gripper's horizontal span once from that clean median.
  3. Turn it into a single padded crop box (full height, centered on the
     detected span) and save it to data/roi_calib.json.
  4. Apply that one static box to every frame.

The crop box is derived purely from pixel content, never from filenames,
capture session, or frame number -- test-time images won't carry any of
that metadata. Using one fixed box for every image also means every crop
comes out the same size, which is what the classifier expects.

Usage:
    python scripts/crop_roi.py [--src image_src] [--dst data/roi_crops] [--pad 1.5]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def detect_gripper_x_span(
    img: np.ndarray,
    y0_frac: float = 0.50,
    y1_frac: float = 0.68,
    dark_thresh: int = 70,
    min_row_dark_frac: float = 0.6,
) -> tuple[int, int] | None:
    """Find the horizontal span of the gripper's wing/arm structure.

    This band (roughly mid-way down the frame) sits below the fingertips
    (so it's not blocked by whatever object is being held) and below the
    lighter-colored pivot hardware, but above where the mounting base
    flares out to the full frame width. It reliably contains solid dark
    gripper material in every observed frame.
    """
    h = img.shape[0]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y0, y1 = int(h * y0_frac), int(h * y1_frac)
    band = gray[y0:y1, :]

    dark_mask = band < dark_thresh
    col_counts = dark_mask.sum(axis=0)
    thresh_count = band.shape[0] * min_row_dark_frac
    dark_cols = np.where(col_counts > thresh_count)[0]

    if len(dark_cols) == 0:
        return None
    return int(dark_cols.min()), int(dark_cols.max())


def crop_box_from_span(
    span: tuple[int, int] | None, img_w: int, pad_factor: float, min_width_frac: float
) -> tuple[int, int]:
    if span is None:
        cx = img_w / 2
        width = img_w * min_width_frac
    else:
        left, right = span
        cx = (left + right) / 2
        width = max(right - left, img_w * min_width_frac)

    crop_w = min(width * pad_factor, img_w)
    x_start = int(max(0, cx - crop_w / 2))
    x_end = int(min(img_w, x_start + crop_w))
    x_start = int(max(0, x_end - crop_w))  # re-pin if clipped at the right edge
    return x_start, x_end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("image_src"))
    parser.add_argument("--dst", type=Path, default=Path("data/roi_crops"))
    parser.add_argument("--pad", type=float, default=1.5, help="Padding factor around the detected gripper span")
    parser.add_argument(
        "--min-width-frac", type=float, default=0.35, help="Minimum crop width as a fraction of image width"
    )
    parser.add_argument(
        "--roi-json",
        type=Path,
        default=Path("data/roi_calib.json"),
        help="Where to save the static ROI crop box, so infer.py can reuse it on new images",
    )
    args = parser.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)

    files = sorted(args.src.glob("*.png"))
    if not files:
        raise SystemExit(f"No .png files found in {args.src}")

    imgs = [cv2.imread(str(f)) for f in files]
    median = np.median(np.stack(imgs, axis=0), axis=0).astype(np.uint8)
    span = detect_gripper_x_span(median)
    h, w = median.shape[:2]
    x_start, x_end = crop_box_from_span(span, w, args.pad, args.min_width_frac)
    print(f"{len(files)} frames, detected span={span}, static crop=[{x_start}:{x_end}]")

    for f, img in zip(files, imgs):
        crop = img[:, x_start:x_end]
        cv2.imwrite(str(args.dst / f.name), crop)

    roi = {"x_start": x_start, "x_end": x_end, "img_w": w, "img_h": h}
    args.roi_json.parent.mkdir(parents=True, exist_ok=True)
    with args.roi_json.open("w") as f:
        json.dump(roi, f, indent=2)
    print(f"saved static ROI crop box to {args.roi_json}")


if __name__ == "__main__":
    main()
