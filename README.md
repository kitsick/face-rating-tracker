# Face Rating Tracker

Live webcam app (OpenCV) that follows a face, draws a green square and shows an
estimated tier and score out of 10 above it.

**Important:** the score is an estimate of how volunteer raters would score a
face. It is not a fact about a person. Use it only on yourself and friends who
agree. For non-commercial learning use only.

## Setup
1. Install Python, then run: pip install -r requirements.txt
2. Download the SCUT-FBP5500 dataset (non-commercial research use only):
   https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
3. Train: python train_rating.py --scut "path\to\SCUT-FBP5500_v2"
4. Run: python rating_tracker.py  (press q to quit)

The face models download automatically the first time you run it.
Datasets and models belong to their authors; see their licenses.