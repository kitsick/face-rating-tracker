"""
Shared helpers for the Face Rating project (used by both train_rating.py and rating_tracker.py).
You normally never need to edit this file, except the TIERS list below if you want
different cut-offs for Sub5 / STN / LTN / MTN / HTN / Chad.
"""
import json
import os
import urllib.request
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Tier cut-offs on the 1-10 scale.  "score < limit" -> that tier.
# Edit these numbers if you disagree with where the lines are drawn.
# ---------------------------------------------------------------------------
TIERS = [
    (4.5, "Sub5"),
    (5.0, "STN"),
    (5.75, "LTN"),
    (6.5, "MTN"),
    (7.5, "HTN"),
    (99.0, "Chad"),
]

def _load_tiers_from_settings(defaults):
    """If settings.json exists, use its cut-offs instead of the defaults above."""
    path = os.path.join(HERE, "settings.json")
    if not os.path.exists(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            cutoffs = json.load(f)["tiers"]
        loaded = sorted((float(v), str(k)) for k, v in cutoffs.items())
        if not loaded:
            raise ValueError("no tiers listed")
        return loaded + [(99.0, "Chad")]
    except Exception as err:  # noqa: BLE001
        print(f"Could not read settings.json ({err}). Using the default tiers.")
        return defaults


TIERS = _load_tiers_from_settings(TIERS)


def tier_for(score10):
    for limit, name in TIERS:
        if score10 < limit:
            return name
    return TIERS[-1][1]


def score5_to_10(s5):
    """Dataset scores are 1..5; we show 1..10."""
    return 1.0 + (s5 - 1.0) * 9.0 / 4.0


# ---------------------------------------------------------------------------
# Files / downloads
# ---------------------------------------------------------------------------
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
INSIGHT_ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"


def ensure_cascade(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        print(f"Downloading {name} (one time only)...")
        urllib.request.urlretrieve(CASCADE_URL + name, path)
    return path


def ensure_insight_models():
    """w600k_mbf.onnx (face features) and genderage.onnx (gender) should sit in this
    folder already. If they are missing, download them once (about 127 MB)."""
    need = ["w600k_mbf.onnx", "genderage.onnx"]
    if all(os.path.exists(os.path.join(HERE, n)) for n in need):
        return
    zpath = os.path.join(HERE, "buffalo_s.zip")
    print("Downloading face models (127 MB, one time only)... please wait")
    urllib.request.urlretrieve(INSIGHT_ZIP_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for n in need:
            z.extract(n, HERE)
    os.remove(zpath)


# ---------------------------------------------------------------------------
# Face detection (OpenCV Haar cascades)
# ---------------------------------------------------------------------------
def _load_cascade(name):
    c = cv2.CascadeClassifier(ensure_cascade(name))
    if c.empty():
        raise RuntimeError(f"Could not load {name}")
    return c


_FRONT = _load_cascade("haarcascade_frontalface_default.xml")
_PROFILE = _load_cascade("haarcascade_profileface.xml")


def detect_face(gray, min_size=30):
    """Biggest face as (x, y, w, h) or None. Works for front and side views."""
    gray = cv2.equalizeHist(gray)
    w_img = gray.shape[1]
    faces = list(_FRONT.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size)))
    if not faces:
        faces = list(_PROFILE.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size)))
    if not faces:
        flipped = cv2.flip(gray, 1)
        for (x, y, w, h) in _PROFILE.detectMultiScale(flipped, 1.1, 5,
                                                      minSize=(min_size, min_size)):
            faces.append((w_img - x - w, y, w, h))
    if not faces:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def square_crop(img, cx, cy, side):
    """Square crop centred on (cx, cy); borders are padded so it is always square."""
    side = int(side)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = x0 + side, y0 + side
    H, W = img.shape[:2]
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - W), max(0, y1 - H)
    crop = img[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if crop.size == 0:
        return None
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return crop


def crop_face(frame, box):
    """The exact crop used for BOTH training and live use (keeps them consistent)."""
    x, y, w, h = box
    return square_crop(frame, x + w / 2, y + h / 2, max(w, h) * 1.3)


def whole_image_crop(img):
    """Fallback for training images where no face box is found: centre square."""
    H, W = img.shape[:2]
    return square_crop(img, W / 2, H / 2, min(H, W))


# ---------------------------------------------------------------------------
# Neural nets (loaded with OpenCV itself - no PyTorch/TensorFlow needed)
# ---------------------------------------------------------------------------
_EMB_NET = None
_GA_NET = None


def _nets():
    global _EMB_NET, _GA_NET
    if _EMB_NET is None:
        ensure_insight_models()
        _EMB_NET = cv2.dnn.readNetFromONNX(os.path.join(HERE, "w600k_mbf.onnx"))
        _GA_NET = cv2.dnn.readNetFromONNX(os.path.join(HERE, "genderage.onnx"))
    return _EMB_NET, _GA_NET


def _embed_once(crop):
    emb_net, _ = _nets()
    blob = cv2.dnn.blobFromImage(cv2.resize(crop, (112, 112)), 1 / 127.5, (112, 112),
                                 (127.5, 127.5, 127.5), swapRB=True)
    emb_net.setInput(blob)
    v = emb_net.forward()[0].astype(np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


def embed(crop):
    """512 numbers describing the face (average of the face and its mirror image)."""
    v = _embed_once(crop) + _embed_once(cv2.flip(crop, 1))
    return v / (np.linalg.norm(v) + 1e-9)


def male_margin(crop):
    """Positive = looks male, negative = looks female (from a small gender model)."""
    _, ga_net = _nets()
    blob = cv2.dnn.blobFromImage(cv2.resize(crop, (96, 96)), 1.0, (96, 96), (0, 0, 0),
                                 swapRB=True)
    ga_net.setInput(blob)
    out = ga_net.forward()[0]
    return float(out[1] - out[0])


# ---------------------------------------------------------------------------
# The trained rating model (made by train_rating.py)
# ---------------------------------------------------------------------------
MODEL_FILE = os.path.join(HERE, "beauty_model.npz")


class BeautyModel:
    """RBF kernel-ridge regression on the face features."""

    def __init__(self, path=MODEL_FILE):
        d = np.load(path)
        self.X = d["X"].astype(np.float64)
        self.alpha = d["alpha"].astype(np.float64)
        self.gamma = float(d["gamma"])
        self.mean = float(d["mean"])
        self.cal_a = float(d["cal_a"])
        self.cal_b = float(d["cal_b"])

    def predict5(self, emb):
        k = np.exp(-self.gamma * np.maximum(2.0 - 2.0 * (self.X @ emb), 0.0))
        p = float(k @ self.alpha + self.mean)
        return float(np.clip(self.cal_a * p + self.cal_b, 1.0, 5.0))

    def score10(self, emb):
        return score5_to_10(self.predict5(emb))
