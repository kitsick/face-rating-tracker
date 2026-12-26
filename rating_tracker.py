"""
Face Rating Tracker
-------------------
Follows a face with the camera view, draws a GREEN SQUARE on it and shows a tier
and a score out of 10 above the head, e.g.  "HTN 6.9/10".

Needs beauty_model.npz (create it once with train_rating.py - see README.txt).

Run:   python rating_tracker.py
Keys:  q = quit      d = toggle full-camera debug view

The score is an ESTIMATE of how a group of volunteer raters would have scored the
face. It is not a fact about a person. Made for non-commercial learning use only.
"""
import os
import time

import cv2
import numpy as np

import fbp_common as C

# ---------------- settings you can change ----------------
CAMERA_INDEX = 0           # 0 = default webcam, try 1 for an external one
OUT_W, OUT_H = 960, 540    # window size
SMOOTHING = 0.12           # camera-follow smoothness (lower = smoother)
FACE_ZOOM = 5.5            # BIGGER = camera shows more of the room
MIN_VIEW = 0.55            # never zoom in closer than this fraction of the frame
DETECT_WIDTH = 640         # frame width used for fast face detection
HOLD_SECONDS = 1.5         # keep last position this long if the face is lost
RATE_EVERY_N_FRAMES = 4    # rate the face every N frames (saves CPU)
SCORE_SMOOTHING = 0.25     # lower = steadier score, slower to react
MALE_ONLY = False           # True = only rate faces that look male (project is for men)
# ----------------------------------------------------------

GREEN = (0, 255, 0)


class Tracker:
    def __init__(self, frame_w, frame_h, model):
        self.model = model
        self.fw, self.fh = frame_w, frame_h
        self.aspect = frame_w / frame_h
        self.cx, self.cy, self.cw = frame_w / 2, frame_h / 2, float(frame_w)
        self.last_seen = 0.0
        self.box = None        # smoothed face box
        self.score = None      # smoothed score out of 10
        self.male = 1.0        # smoothed gender margin (>0 = male)
        self.frame_no = 0

    # ----- camera follow -----
    def _update_view(self, face):
        now = time.time()
        if face is not None:
            x, y, w, h = face
            tcx, tcy = x + w / 2, y + h / 2
            tcw = min(max(w * FACE_ZOOM, self.fw * MIN_VIEW), self.fw)
            self.last_seen = now
        elif now - self.last_seen < HOLD_SECONDS:
            return
        else:
            tcx, tcy, tcw = self.fw / 2, self.fh / 2, float(self.fw)
        self.cx += (tcx - self.cx) * SMOOTHING
        self.cy += (tcy - self.cy) * SMOOTHING
        self.cw += (tcw - self.cw) * SMOOTHING

    def _view_rect(self):
        cw = self.cw
        ch = cw / self.aspect
        x0 = min(max(self.cx - cw / 2, 0), self.fw - cw)
        y0 = min(max(self.cy - ch / 2, 0), self.fh - ch)
        return int(x0), int(y0), int(cw), int(ch)

    # ----- rating -----
    def _rate(self, frame, face):
        crop = C.crop_face(frame, face)
        if crop is None or crop.size == 0:
            return
        margin = C.male_margin(crop)
        self.male += (margin - self.male) * 0.4
        s = self.model.score10(C.embed(crop))
        self.score = s if self.score is None else self.score + (s - self.score) * SCORE_SMOOTHING

    # ----- one frame in, one picture out -----
    def process(self, frame, debug=False):
        self.frame_no += 1
        h, w = frame.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame, (DETECT_WIDTH, int(h * scale)))
        face = C.detect_face(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if face is not None:
            face = tuple(int(v / scale) for v in face)

        if face is None:
            if time.time() - self.last_seen > HOLD_SECONDS:
                self.box, self.score = None, None
        elif self.box is None:
            self.box = tuple(float(v) for v in face)
        else:
            self.box = tuple(b + (f - b) * 0.4 for b, f in zip(self.box, face))

        if face is not None and self.frame_no % RATE_EVERY_N_FRAMES == 0:
            self._rate(frame, face)

        self._update_view(face)
        x0, y0, cw, ch = self._view_rect()

        if debug:
            view = frame.copy()
            cv2.rectangle(view, (x0, y0), (x0 + cw, y0 + ch), (255, 160, 0), 3)
            view = cv2.resize(view, (OUT_W, OUT_H))
            sx, sy, ox, oy = OUT_W / w, OUT_H / h, 0, 0
        else:
            view = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (OUT_W, OUT_H))
            sx, sy, ox, oy = OUT_W / cw, OUT_H / ch, x0, y0

        if self.box is not None:
            bx, by, bw, bh = self.box
            side = max(bw, bh)
            sqx, sqy = bx + bw / 2 - side / 2, by + bh / 2 - side / 2
            p1 = (int((sqx - ox) * sx), int((sqy - oy) * sy))
            p2 = (int((sqx + side - ox) * sx), int((sqy + side - oy) * sy))
            cv2.rectangle(view, p1, p2, GREEN, 3)

            if self.score is None:
                text = "..."
            elif MALE_ONLY and self.male < 0:
                text = "Male-only"
            else:
                text = f"{C.tier_for(self.score)}  {self.score:.1f}/10"
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            ty = max(p1[1] - 8, th + 10)
            cv2.rectangle(view, (p1[0], ty - th - 8), (p1[0] + tw + 12, ty + base), GREEN, -1)
            cv2.putText(view, text, (p1[0] + 6, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 0), 2, cv2.LINE_AA)
        return view


def main():
    if not os.path.exists(C.MODEL_FILE):
        raise SystemExit(
            "beauty_model.npz not found.\n"
            "You must train the rating model once first. Double-click run_training.bat\n"
            "(see README.txt, Part A).")
    model = C.BeautyModel()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Close Zoom/Meet/Teams or any "
                         "browser tab using it, or change CAMERA_INDEX to 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera opened but gave no image.")

    tracker = Tracker(frame.shape[1], frame.shape[0], model)
    debug = False
    print("Running. Press 'q' to quit, 'd' for the full-camera view, 's' to save a screenshot.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        view = tracker.process(frame, debug)
        cv2.imshow("Face Rating Tracker", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            debug = not debug
        if key == ord("s"):
            folder = os.path.join(C.HERE, "screenshots")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, time.strftime("shot_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, view)
            print("Saved", path)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
