# Universal PPE Non-Compliance Detection System

A two-stage YOLO-based pipeline that detects PPE (Personal Protective Equipment) non-compliance across industrial environments. The system identifies workers not wearing helmets or safety vests.

---

## How It Works

Inference runs in two stages per frame:

1. **Person detector**: runs on the full frame, outputs person bounding boxes
2. **PPE detector**: runs on each person crop, classifies PPE compliance

A violation is raised only when `bare_head` or `bare_shirt` is **positively detected** in a crop, not when PPE is simply absent. This avoids false violations when the model cannot make a confident determination on a low-quality crop.

---

## Dataset

The raw datasets are available on Google Drive:

[Download dataset](https://drive.google.com/file/d/11HXKdg6Qv4mQ_MQ_Jtd6Z4Tex5i1CY9g/view?usp=drive_link)

Extract into `data/` so the structure matches:

```
data/
  full_frame/
    warehouse/    2,530 images (.jpeg)  — warehouse scenes, 6 classes
    general/        744 images (.jpg)   — multi-site general, 1 class
  cropped_frame/
    warehouse/    1,303 images (.jpg)   — 10-class PPE schema
    general/      1,313 images (.jpg)   — 4-class PPE schema
  test_videos/
    Footage1.mp4
    Footage2.mp4
    Footage3.mp4
```

**Note:** evaluation videos must not be used for training or model selection.

---

## Project Structure

```
PPEDetection/
  data/
    full_frame/            Raw person detection datasets
    cropped_frame/         Raw PPE detection datasets
    person_detection/      Prepared person detection dataset (80/20 split)
    ppe_detection/         Prepared PPE detection dataset (80/20 split)
    test_videos/           Evaluation videos (inference only)

  scripts/
    prepare_data.py        Filter, remap classes, stratified split
    train.py               Train person then PPE model sequentially
    infer.py               Two-stage inference on evaluation videos
    build_kaggle_notebook.py  Generates notebooks/train_kaggle.ipynb
    build_eval_notebook.py    Generates notebooks/evaluate.ipynb

  notebooks/
    train_kaggle.ipynb     Full pipeline notebook (data prep + training) for Kaggle
    evaluate.ipynb         Evaluation notebook — metrics, plots, confusion matrices

  results/
    runs/detect/
      person_det/weights/best.pt   Trained person detector (YOLOv8s)
      ppe_det/weights/best.pt      Trained PPE detector (YOLOv8s)
    inference/
      Footage1_out.mp4             Annotated inference video
      Footage2_out.mp4
      Footage3_out.mp4
      frames/                      Sample annotated frames (every 30 frames)

  docs/superpowers/specs/
    Stage 1.md             Data design doc
    Stage 2.md             QA + training pipeline architecture
    Stage 3.md             Training spec
    Stage 4.md             Evaluation spec
    Stage 5.md             Inference spec
```

---

## Setup

```bash
pip install ultralytics opencv-python nbformat pandas matplotlib pyyaml
```

Python 3.10+ recommended.

---

## Running the Pipeline

All commands run from the project root.

### Step 1 — Prepare datasets

```bash
python scripts/prepare_data.py
```

Filters warehouse labels to `person` only, remaps the 10-class PPE schema to 4 classes, applies stratified 80/20 train/val splits, and writes `data/person_detection/` and `data/ppe_detection/`.

### Step 2 — Train models (locally)

```bash
python scripts/train.py
```

Trains person detector then PPE detector sequentially. Weights saved to `results/runs/detect/`.

**Or train on Kaggle:**

```bash
python scripts/build_kaggle_notebook.py
# Upload data/ to Kaggle as a dataset, then run notebooks/train_kaggle.ipynb
```

### Step 3 — Evaluate

```bash
python scripts/build_eval_notebook.py
# Open notebooks/evaluate.ipynb and run all cells
```

### Step 4 — Run inference

```bash
python scripts/infer.py
```

Processes all three evaluation videos. Annotated output written to `results/inference/`.

---

## Results

### Person Detector (YOLOv8s)

| Domain    | mAP50  | Precision | Recall |
|-----------|--------|-----------|--------|
| All       | 0.9384 | 0.9221    | 0.9117 |
| Warehouse | 0.9419 | 0.9235    | 0.9136 |
| General   | 0.9310 | 0.9074    | 0.8866 |

Domain gap: 0.011 mAP50 — strong generalisation across sites.

### PPE Detector (YOLOv8s)

| Domain    | mAP50  | Precision | Recall |
|-----------|--------|-----------|--------|
| All       | 0.8865 | 0.9022    | 0.7818 |
| Warehouse | 0.6611 | 0.7058    | 0.6323 |
| General   | 0.9160 | 0.8588    | 0.8477 |

Domain gap: 0.255 mAP50 — significant warehouse generalisation gap.

### PPE Per-Class

| Class       | AP50   | Recall |
|-------------|--------|--------|
| bare_shirt  | 0.9794 | 0.9147 |
| bare_head   | 0.8855 | 0.7455 |
| safety_vest | 0.8631 | 0.7288 |
| helmet      | 0.8179 | 0.7381 |

### Known Limitations

- PPE model recall is 0.782 overall — misses ~1 in 5 violations
- Warehouse domain significantly weaker (mAP50 0.661 vs 0.916 general)
- Orange safety vests not detected — training data biased toward yellow/green vests
- No coverage of gloves or hair nets

---

## Class Schema

| Class         | Meaning                    | Signal         |
|---------------|----------------------------|----------------|
| `bare_head`   | Head visible, no helmet    | Non-compliant  |
| `bare_shirt`  | Torso visible, no vest     | Non-compliant  |
| `helmet`      | Helmet worn                | Compliant      |
| `safety_vest` | Safety vest worn           | Compliant      |

---

## Confidence Thresholds

Derived from Stage 4 evaluation:

| Model  | Threshold | Rationale |
|--------|-----------|-----------|
| Person | 0.25      | Balanced P/R at F1 peak (P=0.922, R=0.912) |
| PPE    | 0.20      | Lower to improve recall in safety-critical context (P=0.902, R=0.782) |

---

## Tech Stack

- **Ultralytics YOLOv8** — training, validation, inference
- **OpenCV** — video I/O and frame annotation
- **Python 3.10**, pandas, matplotlib, PyYAML, nbformat
