"""Auto-crop the gripper ROI out of raw camera frames.

The camera is fixed within a recording session and always looks up at a
two-finger gripper that hangs roughly in the horizontal center of the
frame. Different sessions (identified by capture date in the filename)
can have slightly different camera mounting/framing.

A naive per-frame "find the dark pixels" crop is unreliable here: held
objects sometimes occlude a finger, and mirror/cable/shadow clutter in
the background is just as dark as the gripper. So instead we:

  1. Group frames by session (capture date).
  2. Build a median image per session -> transient held objects mostly
     wash out while the static gripper structure stays sharp.
  3. Detect the gripper's horizontal span once from that clean median.
  4. Apply one padded, session-specific crop box to every frame in the
     session (full height, centered on the detected span).

Usage:
    python scripts/crop_roi.py [--src image_src] [--dst data/roi_crops] [--pad 1.5]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SESSION_RE = re.compile(r"rgb_(\d{8})_")


def session_key(path: Path) -> str:
    m = SESSION_RE.match(path.name)
    return m.group(1) if m else "unknown"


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
        "--crops-json",
        type=Path,
        default=Path("data/session_crops.json"),
        help="Where to save per-session crop boxes, so infer.py can reuse them without re-deriving a median image",
    )
    args = parser.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)

    files = sorted(args.src.glob("*.png"))
    if not files:
        raise SystemExit(f"No .png files found in {args.src}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        groups[session_key(f)].append(f)

    session_crops: dict[str, dict] = {}
    for key, group_files in groups.items():
        imgs = [cv2.imread(str(f)) for f in group_files]
        median = np.median(np.stack(imgs, axis=0), axis=0).astype(np.uint8)
        span = detect_gripper_x_span(median)
        h, w = median.shape[:2]
        x_start, x_end = crop_box_from_span(span, w, args.pad, args.min_width_frac)
        print(f"session {key}: {len(group_files)} frames, detected span={span}, crop=[{x_start}:{x_end}]")
        session_crops[key] = {"x_start": x_start, "x_end": x_end, "img_w": w, "img_h": h}

        for f, img in zip(group_files, imgs):
            crop = img[:, x_start:x_end]
            out_path = args.dst / f.name
            cv2.imwrite(str(out_path), crop)

    args.crops_json.parent.mkdir(parents=True, exist_ok=True)
    with args.crops_json.open("w") as f:
        json.dump(session_crops, f, indent=2)
    print(f"saved session crop boxes to {args.crops_json}")


if __name__ == "__main__":
    main()
