# Computer Vision Homework

Homework assignments for the Computer Vision course at Constructor University.

## Contents

| Folder | Topic |
|---|---|
| `hw3/` | Underwater vision: light attenuation in water, dark channel prior dehazing, white balance and colour correction, flat-port refraction, homographies and ORB feature matching |
| `hw4/` | Optical flow and tracking: image gradients, Lucas-Kanade from scratch, KLT tracking, image enhancement vs tracking quality, dense optical flow on ROV pipeline footage |

## Structure

computer-vision-homework/
├── hw3/
│ ├── hw3.ipynb notebook with results and answers
│ └── underwater.py implementations used by the notebook
└── hw4/
    ├── hw4.ipynb notebook with results and answers
    ├── hw4_utils.py course-provided helpers
    ├── requirements.txt
    └── data/ Sweden night sequence and pipeline clips


1. Install the dependencies:

pip install -r hw4/requirements.txt

2. Open a notebook in Jupyter or Google Colab and run all cells.

The notebooks are saved with their outputs, so the results can be viewed directly on GitHub without running anything.

## Tools

Python, NumPy, OpenCV, Matplotlib
