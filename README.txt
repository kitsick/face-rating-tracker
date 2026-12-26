FACE RATING TRACKER  (OpenCV project 2)
=======================================
Follows a man's face with the camera view, draws a GREEN SQUARE on it and shows a
tier + score out of 10 above the head, for example:   HTN 6.9/10

Tiers (score out of 10):   Sub5 <4.5 | STN 4.5-5.0 | LTN 5.0-5.75 | MTN 5.75-6.5 |
                           HTN 6.5-7.5 | Chad 7.5+
You can change these numbers: open fbp_common.py in Notepad and edit the TIERS list.

IMPORTANT - READ THIS
  * The score is an ESTIMATE of how a group of volunteer raters would score a face.
    Looks cannot be measured exactly, so it is never "100% accurate". Treat it as a
    fun experiment. Please only use it on yourself and friends who agree to it.
  * Everything runs on your own PC. No photos are uploaded anywhere.
  * The datasets and face models used here are for NON-COMMERCIAL research/learning
    only. You may not sell this app.

FILES (keep them all together in this one folder)
  run_training.bat      Part A - train the rating model (do this ONCE)
  run.bat               Part B - start the camera app
  train_rating.py       the training program
  rating_tracker.py     the camera app
  fbp_common.py         shared code (+ the tier cut-offs)
  w600k_mbf.onnx        face-feature model (turns a face into numbers)
  genderage.onnx        used so only male faces get rated
  haarcascade_*.xml     face finder

------------------------------------------------------------------------------
PART A - TRAIN THE MODEL (once, about 5-10 minutes)
------------------------------------------------------------------------------
1. Download the SCUT-FBP5500 dataset (172 MB, free, ~5,500 faces rated by 60 people):
     https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
   On that page open "Download link2" (Google Drive) and download the zip.
2. Right-click the zip -> Extract All. Remember where the extracted folder is.
3. Double-click  run_training.bat
4. When it asks "Folder:", drag the extracted dataset folder into the black window
   (or type its path) and press Enter. Wait until it says DONE.
   It prints a "correlation" number: how closely it agrees with the human raters on
   faces it has never seen (1.0 = perfect). A file beauty_model.npz appears.

------------------------------------------------------------------------------
PART B - RUN THE CAMERA APP
------------------------------------------------------------------------------
1. Double-click  run.bat   (click Allow if Windows asks for camera access).
2. Keys (click the camera window first):  q = quit    d = full-camera view

------------------------------------------------------------------------------
OPTIONAL - MORE TRAINING DATA (MEBeauty, a second dataset)
------------------------------------------------------------------------------
Adding a second, more multi-ethnic dataset gives the model more faces to learn from.
1. Make a free account at huggingface.co and log in.
2. Open  https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty
   and accept its terms (non-commercial academic research only).
3. huggingface.co -> your profile -> Settings -> Access Tokens -> create a token
   with "Read" access and copy it.
4. Open a terminal in this folder (click the folder address bar, type cmd, Enter):
     pip install datasets pillow
     huggingface-cli login          (paste the token; if that command is not found, use:  hf auth login)
     python train_rating.py --scut "C:\path\to\SCUT-FBP5500_v2" --mebeauty
   If MEBeauty cannot be loaded, the program says why and continues with SCUT only.

TWEAKS (edit the numbers at the top of rating_tracker.py with Notepad)
  FACE_ZOOM 5.5          bigger = camera shows more of the room
  SCORE_SMOOTHING 0.25   lower = steadier score
  MALE_ONLY True         set to False to rate any face (not recommended)

TROUBLESHOOTING
  "Could not open the camera"  -> close Zoom/Meet/Teams/browser tabs using it.
  "'python' is not recognized" -> install Python from python.org and tick
                                  "Add Python to PATH" during setup.
