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
   The camera is fixed within a recording session, but framing differs
   slightly *between* sessions (identified by the date in the filename).
   A naive per-frame "find the dark pixels" crop is unreliable — held
   objects can occlude a finger, and mirror/cable/shadow clutter is just
   as dark as the gripper — so instead it builds a **median image per
   session** (which washes out the transient held object and leaves the
   static gripper structure sharp), detects the gripper's horizontal span
   once from that clean median, and applies one padded crop box to every
   frame in the session. Output: `data/roi_crops/`.
4. **`scripts/make_dataset.py`** — splits the crops into an Ultralytics
   classification layout (`data/classify/{train,val}/{success,fail}/`),
   stratified per class so both classes appear in validation.
5. **`scripts/train.py`** — fine-tunes a YOLO classification model
   (`yolo11n-cls.pt` by default) on `data/classify/`.

## Usage

```bash
pip install -r requirements.txt

python scripts/crop_roi.py          # image_src/ -> data/roi_crops/
python scripts/make_dataset.py      # -> data/classify/{train,val}/{success,fail}/
python scripts/train.py --epochs 100
```

Trained weights land in `runs/classify/grasp_success/weights/best.pt`.

Run inference on a new **raw** (uncropped) test image — this crops the ROI,
classifies it, and saves an annotated copy with the ROI box and predicted
label drawn on it:

```bash
python scripts/infer.py path/to/image.png
# -> path/to/image_pred.png, e.g. green box + "success 0.98" or red + "fail 0.99"
```

If the image's filename matches a known recording session (`rgb_<date>_...`,
see `data/session_crops.json`), it reuses that session's calibrated crop
box. Otherwise it falls back to detecting the gripper span directly on
that single frame (less robust — see `crop_roi.py`'s docstring).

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
- The two recording sessions were auto-clustered by the date embedded in
  the filename (`rgb_YYYYMMDD_...`). If you add frames from a new
  session/camera position, `crop_roi.py` will calibrate a new crop box
  for it automatically — no manual tuning needed — but it's worth
  eyeballing `data/roi_crops/` after adding new sessions.
- To actually improve generalization: collect many more grasp attempts
  (ideally hundreds+) across varied objects/lighting, keep the ROI crop
  step, and consider a larger model (`yolo11s-cls.pt`/`yolo11m-cls.pt`)
  once there's enough data to support it.
