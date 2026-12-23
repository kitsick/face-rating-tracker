"""
Train the face-rating model.

Basic (SCUT-FBP5500 only, male faces):
    python train_rating.py --scut "C:\\path\\to\\SCUT-FBP5500_v2"

Bigger (also add MEBeauty - needs a free Hugging Face account, see README.txt):
    python train_rating.py --scut "C:\\path\\to\\SCUT-FBP5500_v2" --mebeauty

Other options:
    --all-faces    train on male AND female faces (default: male faces only)

Output: beauty_model.npz  (next to this file). rating_tracker.py uses it.
Datasets are for NON-COMMERCIAL research/learning use only (see their licenses).
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np

import fbp_common as C

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
LABEL_RE = re.compile(r"^\s*(\S+\.(?:jpg|jpeg|png|bmp))\s+([0-9]*\.?[0-9]+)\s*$", re.I)


# ----------------------------------------------------------------- SCUT-FBP5500
def collect_scut(folder, male_only):
    folder = folder.strip().strip('"').strip("'")
    if not os.path.isdir(folder):
        sys.exit(f"Folder not found: {folder}")

    images = {}  # file name (lower) -> full path
    txt_files = []
    for root, _, files in os.walk(folder):
        for f in files:
            low = f.lower()
            if low.endswith(IMG_EXT):
                images.setdefault(low, os.path.join(root, f))
            elif low.endswith(".txt"):
                txt_files.append(os.path.join(root, f))
    if not images:
        sys.exit("No images found in that folder. Did you unzip the dataset and point to it?")

    # find the labels file: the .txt with the most "name.jpg 3.25" lines
    best, best_labels = None, {}
    for tf in txt_files:
        labels = {}
        try:
            with open(tf, "r", errors="ignore") as fh:
                for line in fh:
                    m = LABEL_RE.match(line)
                    if m:
                        labels[m.group(1).lower()] = float(m.group(2))
        except OSError:
            continue
        better = len(labels) > len(best_labels) or (
            len(labels) == len(best_labels) and "all_labels" in os.path.basename(tf).lower())
        if better:
            best, best_labels = tf, labels
    if not best_labels:
        sys.exit("Could not find the labels file (a .txt with lines like 'AM1.jpg 2.85').")
    print(f"SCUT labels file: {best}  ({len(best_labels)} labelled faces)")

    items = []
    for name, score in best_labels.items():
        path = images.get(name)
        if path is None:
            continue
        if male_only and not (name.startswith("am") or name.startswith("cm")):
            continue
        items.append((path, score))
    print(f"SCUT faces used: {len(items)}" + ("  (male only: AM + CM)" if male_only else ""))
    if len(items) < 30:
        sys.exit("Too few SCUT faces matched. Check the folder you gave.")
    return items


# --------------------------------------------------------------------- features
def features_from_bgr(img):
    """image -> 512-number feature (or None). Same crop logic as the live app."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    box = C.detect_face(gray, min_size=30)
    crop = C.crop_face(img, box) if box is not None else C.whole_image_crop(img)
    if crop is None or crop.size == 0:
        return None, None
    return C.embed(crop), C.male_margin(crop)


def extract_scut(items):
    X, y = [], []
    for i, (path, score) in enumerate(items, 1):
        img = cv2.imread(path)
        if img is None:
            continue
        f, _ = features_from_bgr(img)
        if f is not None:
            X.append(f)
            y.append(score)
        if i % 250 == 0 or i == len(items):
            print(f"  SCUT features: {i}/{len(items)}")
    return np.array(X), np.array(y)


# -------------------------------------------------------------------- MEBeauty
def extract_mebeauty(male_only):
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError:
        print("\n[MEBeauty skipped] The 'datasets' package is not installed.\n"
              "Run:  pip install datasets pillow   then try again.\n")
        return None, None
    try:
        parts = [load_dataset("dr-irina-lebedeva/MEBeauty", split=s)
                 for s in ("train", "validation", "test")]
        ds = concatenate_datasets(parts)
    except Exception as e:  # noqa: BLE001
        print("\n[MEBeauty skipped] Could not load it. You must (1) open the dataset page on\n"
              "huggingface.co/datasets/dr-irina-lebedeva/MEBeauty, log in and accept the terms,\n"
              "and (2) run  huggingface-cli login  (or  hf auth login ) in the terminal.\n"
              f"Details: {str(e)[:300]}\n")
        return None, None

    X, y, n_total = [], [], len(ds)
    for i in range(n_total):
        row = ds[i]
        pil = row["image"].convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        f, margin = features_from_bgr(img)
        if f is None:
            continue
        if male_only and margin < 0:
            continue
        X.append(f)
        y.append(1.0 + (float(row["beauty_score"]) - 1.0) * 4.0 / 9.0)  # 1..10 -> 1..5
        if (i + 1) % 250 == 0 or i + 1 == n_total:
            print(f"  MEBeauty features: {i + 1}/{n_total}")
    print(f"MEBeauty faces used: {len(X)}")
    if len(X) < 30:
        return None, None
    return np.array(X), np.array(y)


# ------------------------------------------------------------------ regression
def rbf(A, B, gamma):
    return np.exp(-gamma * np.maximum(2.0 - 2.0 * (A @ B.T), 0.0))


def cv_predict(X, y, gamma, lam, k=5):
    n = len(y)
    idx = np.random.RandomState(0).permutation(n)
    oof = np.zeros(n)
    for fold in np.array_split(idx, k):
        tr = np.setdiff1d(idx, fold)
        m = y[tr].mean()
        K = rbf(X[tr], X[tr], gamma)
        al = np.linalg.solve(K + lam * np.eye(len(tr)), y[tr] - m)
        oof[fold] = rbf(X[fold], X[tr], gamma) @ al + m
    return oof


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True, help="folder of the unzipped SCUT-FBP5500 dataset")
    ap.add_argument("--mebeauty", action="store_true", help="also use MEBeauty (extra data)")
    ap.add_argument("--all-faces", action="store_true", help="male AND female faces")
    args = ap.parse_args()
    male_only = not args.all_faces

    print("Step 1/3: reading SCUT-FBP5500 ...")
    items = collect_scut(args.scut, male_only)
    X1, y1 = extract_scut(items)
    sets = [("SCUT", X1, y1)]

    if args.mebeauty:
        print("Step 1b: adding MEBeauty ...")
        X2, y2 = extract_mebeauty(male_only)
        if X2 is not None:
            sets.append(("MEBeauty", X2, y2))

    # Different datasets use different rater groups, so put every extra dataset on the
    # same scale as SCUT before mixing them.
    ref_mean, ref_std = y1.mean(), y1.std() + 1e-9
    Xs, ys = [X1], [y1]
    for name, Xn, yn in sets[1:]:
        yn = ref_mean + (yn - yn.mean()) / (yn.std() + 1e-9) * ref_std
        Xs.append(Xn)
        ys.append(yn)
    X, y = np.vstack(Xs), np.concatenate(ys)
    print(f"\nTotal training faces: {len(y)}  "
          + "  ".join(f"{n}={len(v)}" for n, _, v in sets))

    print("\nStep 2/3: choosing the best settings (5-fold cross-validation) ...")
    best = None
    for gamma in (1.0, 2.0, 4.0):
        for lam in (0.03, 0.1, 0.3, 1.0):
            oof = cv_predict(X, y, gamma, lam)
            r = pearson(oof, y)
            print(f"  gamma={gamma:<4} lambda={lam:<5} correlation={r:.3f}")
            if best is None or r > best[0]:
                best = (r, gamma, lam, oof)
    r, gamma, lam, oof = best

    # stretch predictions back to the real spread (regression squeezes towards the middle)
    A = np.vstack([oof, np.ones_like(oof)]).T
    cal_a, cal_b = np.linalg.lstsq(A, y, rcond=None)[0]
    if cal_a <= 0:  # safety: never flip the scores
        cal_a, cal_b = 1.0, 0.0
    cal = np.clip(cal_a * oof + cal_b, 1, 5)
    mae10 = float(np.mean(np.abs(C.score5_to_10(cal) - C.score5_to_10(y))))
    print(f"\nBest: gamma={gamma}, lambda={lam}")
    print(f"Honest test score (never-seen faces): correlation with human raters = {r:.3f}")
    print(f"Average error = {mae10:.2f} points out of 10")
    print("(1.0 would be perfect, 0 would be random guessing. Higher is better.)")

    names = [t for _, t in C.TIERS]
    tiers = [C.tier_for(s) for s in C.score5_to_10(cal)]
    print("Tier spread on the training faces: "
          + ", ".join(f"{n} {100 * tiers.count(n) / len(tiers):.0f}%" for n in names))

    print("\nStep 3/3: training the final model and saving it ...")
    mean = float(y.mean())
    K = rbf(X, X, gamma)
    alpha = np.linalg.solve(K + lam * np.eye(len(y)), y - mean)
    np.savez_compressed(C.MODEL_FILE, X=X.astype(np.float32), alpha=alpha.astype(np.float32),
                        gamma=gamma, mean=mean, cal_a=cal_a, cal_b=cal_b)
    print(f"\nDONE. Saved: {C.MODEL_FILE}\nNow start the camera app with run.bat")


if __name__ == "__main__":
    main()
