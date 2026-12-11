# HW4: Optical Flow and Tracking

**Computer Vision — Constructor University**

---

## Contents

```
hw4/
├── hw4.ipynb          ← the assignment notebook
├── hw4_utils.py       ← helper functions (do not modify)
├── requirements.txt
├── README.md
└── data/
    ├── sweden/
    │   ├── night/         ← 14-frame ROV night sequence (CAPT0240–CAPT0254)
    │   └── overlay_mask.png
    └── pipeline/          ← three ROV pipeline clips (Extension only)
        ├── NORM0158_18s/
        ├── NORM0166_0s/
        ├── NORM0173_6s/
        └── overlay_mask.png
```

*Sweden footage and pipeline clips: Constructor University Ocean Lab / Swedish coast, June 2025.
Course use only — do not redistribute.*

---

## Setup

### Option A — Google Colab (recommended)

1. Upload the entire `hw4` folder to your Google Drive.
2. Open `hw4.ipynb` in Colab.
3. Run the Setup cell: it mounts your Drive and changes into the `hw4` directory.
4. If you placed the folder somewhere other than `MyDrive/hw4`, update `HW4_DIR` in the Setup cell.

### Option B — Local Jupyter

```bash
cd hw4
pip install -r requirements.txt
jupyter notebook hw4.ipynb
```

Tested with Python 3.10, NumPy 1.26, OpenCV 4.9, Matplotlib 3.8.

---

## Your Video (Part 3)

Shoot a **5–10 second video** with your phone around campus (longer videos are truncated to ~10 s):

- Include a mix of textured regions (buildings, paths) and low-texture regions (sky, plain walls).
- Include both slow and fast camera motion (a slow pan followed by a quick rotation).
- Good lighting preferred; outdoors or well-lit indoor both work.
- Accepted formats: MP4, MOV, AVI.

**If your video has very few short tracks** (most tracks survive the whole sequence), record a second clip with faster motion or lower light — you need at least three clearly failed tracks to answer Q4 meaningfully.

**On Colab:** Upload your video to `MyDrive/hw4/` and set `VIDEO_PATH` in Part 3 to its filename
(e.g. `"campus_walk.mp4"`). If you encounter codec errors, convert to H.264 MP4 first
(e.g. with VLC or ffmpeg: `ffmpeg -i input.mov -c:v libx264 output.mp4`).

**Locally:** Place the video file inside the `hw4/` folder and set `VIDEO_PATH` accordingly.

---

## HW3 Functions (Part 4)

Part 4 reuses `gray_world` and `dehaze` from HW3. If this is a fresh session, copy the relevant
function definitions from your completed `hw3.ipynb` into this notebook's Setup cell, or
paste them before the Part 4 cells. If they are not available, fallbacks are used automatically.

---

## Submission

Submit your **executed** `hw4.ipynb` with all cell outputs visible (including figures).
Answer Q1–Q5 (and QA if you do the Extension) in the designated cells.

You do **not** need to submit your video file. The word limits on questions are guides, not hard
limits — a precise, complete answer is preferred over a padded one.
