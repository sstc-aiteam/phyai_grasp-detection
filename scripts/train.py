"""Train a YOLO image classifier on the cropped grasp-success dataset.

Thin wrapper around the Ultralytics API so hyperparameters are easy to see
and change. Equivalent to running the `yolo classify train` CLI directly.

Usage:
    python scripts/train.py [--data data/classify] [--model yolo11n-cls.pt]
                             [--epochs 100] [--imgsz 224]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/classify"))
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Base checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default="grasp_success")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
    )


if __name__ == "__main__":
    main()
