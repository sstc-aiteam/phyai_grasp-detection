"""Run grasp-success inference on a single test image.

Loads an image, crops the gripper ROI the same way training data was
cropped, classifies the crop with a trained YOLO classification model,
and draws the ROI box + predicted label back onto the original image.

ROI crop box selection:
  1. Reuse the static crop box calibrated on the whole training set (see
     data/roi_calib.json, written by crop_roi.py), as long as this image
     has the same resolution as the training frames. This is the robust
     path, since it was derived from a median image built across many
     frames.
  2. Otherwise (e.g. an unexpected resolution) fall back to detecting the
     gripper span directly on this single frame. This is less robust
     (see crop_roi.py's docstring for why) but is a reasonable
     best-effort default.

Usage:
    python scripts/infer.py path/to/image.png
    python scripts/infer.py path/to/image.png --model runs/classify/grasp_success/weights/best.pt --out pred.png
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from crop_roi import crop_box_from_span, detect_gripper_x_span


def get_crop_box(img: np.ndarray, img_w: int, img_h: int, roi_json: Path, pad: float, min_width_frac: float):
    if roi_json.exists():
        roi = json.loads(roi_json.read_text())
        if roi["img_w"] == img_w and roi["img_h"] == img_h:
            print("using calibrated static ROI crop box")
            return roi["x_start"], roi["x_end"]

    print(f"no calibrated ROI box (missing {roi_json} or resolution mismatch); detecting from this frame")
    span = detect_gripper_x_span(img)
    return crop_box_from_span(span, img_w, pad, min_width_frac)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Test image to classify")
    parser.add_argument(
        "--model", type=Path, default=Path("runs/classify/grasp_success/weights/best.pt"), help="Trained YOLO cls weights"
    )
    parser.add_argument("--roi-json", type=Path, default=Path("data/roi_calib.json"))
    parser.add_argument("--pad", type=float, default=1.5, help="Padding factor, used only for the fallback path")
    parser.add_argument("--min-width-frac", type=float, default=0.35, help="Used only for the fallback path")
    parser.add_argument("--out", type=Path, default=None, help="Where to save the annotated image (default: <image>_pred.png)")
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")
    if not args.model.exists():
        raise SystemExit(f"Model weights not found: {args.model} (train one with scripts/train.py first)")

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")
    h, w = img.shape[:2]

    x_start, x_end = get_crop_box(img, w, h, args.roi_json, args.pad, args.min_width_frac)
    crop = img[:, x_start:x_end]

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    result = model.predict(source=crop, verbose=False)[0]
    top1 = int(result.probs.top1)
    conf = float(result.probs.top1conf)
    label = result.names[top1]

    color = (0, 200, 0) if label == "success" else (0, 0, 220)
    annotated = img.copy()
    cv2.rectangle(annotated, (x_start, 0), (x_end, h - 1), color, 3)
    text = f"{label} {conf:.2f}"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    text_y = max(th + baseline + 10, 30)
    cv2.rectangle(annotated, (x_start, text_y - th - baseline - 10), (x_start + tw + 10, text_y), color, -1)
    cv2.putText(annotated, text, (x_start + 5, text_y - baseline - 5), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    out_path = args.out or args.image.with_name(args.image.stem + "_pred.png")
    cv2.imwrite(str(out_path), annotated)
    print(f"prediction: {label} ({conf:.3f})")
    print(f"saved annotated image to {out_path}")


if __name__ == "__main__":
    main()
