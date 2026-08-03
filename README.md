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

## Known limitations

- **31 labeled images total** (13 fail / 18 success, ~24 train / 7 val
  after splitting). This is far too little data for a classifier that
  will generalize to new objects, lighting, or gripper positions — treat
  the current pipeline as scaffolding to validate the approach, not a
  production model. Training accuracy will look deceptively perfect
  (the model can memorize 24 images); trust it only as a sanity check
  that the pipeline runs end-to-end.
- Labels were assigned by visually inspecting each frame (see
  `data/labels.csv`); there's no independent ground truth. Three frames
  where an object floated in the background, detached from the fingers,
  were labeled `fail`, since the object wasn't actually held.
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
