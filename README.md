# Grasp Success Classification

Classifies whether a robot's two-finger gripper is holding an object
(`success`) or came up empty (`fail`), from a fixed camera looking up at
the gripper.

## Pipeline

1. **`image_src/`** — raw camera frames (`rgb_<date>_<time>_<frac>.png`).
2. **`data/labels.csv`** — hand-labeled ground truth (`filename,label`),
   assigned by visual inspection since no automatic grasp-success signal
   was available. Fix labels here if any are wrong, then re-run steps 2-3.
3. **`scripts/crop_roi.py`** — crops each frame down to the gripper ROI.
   A naive per-frame "find the dark pixels" crop is unreliable — held
   objects can occlude a finger, and mirror/cable/shadow clutter is just
   as dark as the gripper — so instead it builds a **median image across
   all frames** (which washes out the transient held object and leaves
   the static gripper structure sharp), detects the gripper's horizontal
   span once from that clean median, and applies **one static, padded
   crop box to every frame** — never based on filename, session, or frame
   number, since test-time images won't carry any of that metadata. The
   box is saved to `data/roi_calib.json`. Output: `data/roi_crops/`.
4. **`scripts/make_dataset.py`** — splits the crops into an Ultralytics
   classification layout (`data/classify/{train,val}/{success,fail}/`),
   stratified per class so both classes appear in validation.
5. **`scripts/train.py`** — fine-tunes a YOLO classification model
   (`yolo26n-cls.pt` by default) on `data/classify/`.
6. **`scripts/infer.py`** — runs inference on a new raw image: crops the
   ROI, classifies it, and saves an annotated copy with the ROI box and
   predicted label drawn on it.
7. **`scripts/append_data.py`** — grows the dataset from a new raw-frame
   directory captured with the same fixed camera: reuses the existing
   static ROI crop (never recalibrated), pseudo-labels each crop with a
   trained model, and appends the results to `data/roi_crops/` and
   `data/labels.csv`. Pseudo-labels aren't verified ground truth — spot
   check low-confidence predictions (printed at the end) before
   re-running `make_dataset.py`/`train.py`.

## Usage

```bash
pip install -r requirements.txt

python scripts/crop_roi.py          # image_src/ -> data/roi_crops/
python scripts/make_dataset.py      # -> data/classify/{train,val}/{success,fail}/
python scripts/train.py --epochs 100
```

Trained weights land in `runs/classify/<name>/weights/best.pt`, where
`<name>` is `grasp_success` by default (override with `train.py --name`).

Run inference on a new **raw** (uncropped) test image — this crops the ROI,
classifies it, and saves an annotated copy with the ROI box and predicted
label drawn on it:

```bash
python scripts/infer.py path/to/image.png
# -> path/to/image_pred.png, e.g. green box + "success 0.98" or red + "fail 0.99"

# point at a specific run's weights and output path if not using the defaults:
python scripts/infer.py path/to/image.png \
    --model runs/classify/grasp_success/weights/best.pt \
    --out path/to/pred.png
```

By default it crops using the static ROI box calibrated across the whole
training set (`data/roi_calib.json`, override with `--roi-json`), as long
as the image resolution matches. Otherwise it falls back to detecting the
gripper span directly on that single frame (less robust — see
`crop_roi.py`'s docstring) using the `--pad`/`--min-width-frac` knobs from
`crop_roi.py`.

To grow the dataset from a new batch of raw frames (same fixed camera),
crop + pseudo-label them with a trained model, then re-split and re-train:

```bash
python scripts/append_data.py image_src-2   # -> data/roi_crops/, data/labels.csv
python scripts/make_dataset.py
python scripts/train.py --epochs 100
```

## Known limitations

- **319 labeled images total** (298 fail / 21 success, split into 238/17
  train and 60/4 val). The classes are heavily imbalanced (~14:1
  fail:success) and val only has 4 `success` examples, so val metrics on
  `success` are noisy — a model that always predicts `fail` would score
  ~93% overall accuracy. Treat per-class recall, not overall accuracy, as
  the metric that matters, and keep collecting `success` examples.
- Most labels beyond the original hand-labeled set are **pseudo-labels**
  from `scripts/append_data.py` (a trained model's predictions, not
  independent ground truth) — spot check low-confidence rows flagged by
  that script. The original hand-labeled frames were assigned by visually
  inspecting each one (see `data/labels.csv`); three frames where an
  object floated in the background, detached from the fingers, were
  labeled `fail`, since the object wasn't actually held.
- The crop box is calibrated once from a median across **all** frames in
  `image_src/`, then applied statically to every image (train and test
  alike) — it does not depend on filename, session, or camera
  repositioning. If the camera moves significantly or you add frames from
  a meaningfully different setup, re-run `crop_roi.py` and eyeball
  `data/roi_crops/` to confirm the static box still frames the gripper
  well.
- To actually improve generalization: collect many more grasp attempts
  (ideally hundreds+) across varied objects/lighting, keep the ROI crop
  step, and consider a larger model (`yolo26s-cls.pt`/`yolo26m-cls.pt`)
  once there's enough data to support it.
