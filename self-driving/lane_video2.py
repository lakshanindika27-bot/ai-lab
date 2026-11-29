import sys
import cv2
import numpy as np

Y_HORIZON, Y_HOOD = 0.36, 0.68


class Lane:
    """Tracks one lane line as x = m*y + b with smoothing and short-term memory."""

    def __init__(self, alpha=0.2, max_missing=20):
        self.p = None
        self.missing = 0
        self.alpha = alpha
        self.max_missing = max_missing

    def update(self, meas, h):
        if meas is not None and self.p is not None:
            yb = h * Y_HOOD
            if abs((meas[0] * yb + meas[1]) - (self.p[0] * yb + self.p[1])) > 0.12 * h * 1.77:
                meas = None
        if meas is not None:
            m = np.array(meas)
            self.p = m if self.p is None else (1 - self.alpha) * self.p + self.alpha * m
            self.missing = 0
        else:
            self.missing += 1
            if self.missing > self.max_missing:
                self.p = None
        return self.p is not None, self.missing == 0

    def endpoints(self, h):
        m, b = self.p
        yt, yb = int(h * Y_HORIZON) + 15, int(h * Y_HOOD)
        return (int(m * yb + b), yb, int(m * yt + b), yt)


def roi(edges):
    h, w = edges.shape
    mask = np.zeros_like(edges)
    poly = np.array([[(int(w * 0.05), int(h * Y_HOOD)), (int(w * 0.40), int(h * Y_HORIZON)),
                      (int(w * 0.62), int(h * Y_HORIZON)), (int(w * 0.95), int(h * Y_HOOD))]], np.int32)
    cv2.fillPoly(mask, poly, 255)
    return cv2.bitwise_and(edges, mask)


def fit_side(segs, w, h, side):
    xs, ys, ws = [], [], []
    cx = w / 2
    for x1, y1, x2, y2 in segs:
        if x2 == x1:
            continue
        s = (y2 - y1) / (x2 - x1)
        if abs(s) < 0.3 or abs(s) > 3:
            continue
        xm = (x1 + x2) / 2
        if side == "left" and not (s < 0 and xm < cx * 1.05):
            continue
        if side == "right" and not (s > 0 and xm > cx * 0.95):
            continue
        L = np.hypot(x2 - x1, y2 - y1)
        xs += [x1, x2]; ys += [y1, y2]; ws += [L, L]
    if len(xs) < 4:
        return None
    m, b = np.polyfit(ys, xs, 1, w=ws)
    return (m, b)


def detect_segments(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0, 0), 12)
    paint = ((gray.astype(np.int16) - bg.astype(np.int16)) > 18) & (gray > 120)
    paint = paint.astype(np.uint8) * 255
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    edges = cv2.bitwise_and(edges, cv2.dilate(paint, np.ones((5, 5), np.uint8)))
    raw = cv2.HoughLinesP(roi(edges), 1, np.pi / 180, 10, minLineLength=10, maxLineGap=50)
    return np.asarray(raw).reshape(-1, 4) if raw is not None else np.empty((0, 4))


class LaneTracker:
    def __init__(self):
        self.left, self.right = Lane(), Lane()

    def process(self, img):
        h, w = img.shape[:2]
        segs = detect_segments(img)
        out = img.copy()
        n_live = 0
        for lane, side in ((self.left, "left"), (self.right, "right")):
            present, live = lane.update(fit_side(segs, w, h, side), h)
            if present:
                color = (0, 255, 0) if live else (0, 200, 255)
                l = lane.endpoints(h)
                cv2.line(out, l[:2], l[2:], color, 4)
            n_live += live
        return out, n_live, (self.left.p, self.right.p)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tr = LaneTracker()
    n = shown = live2 = 0
    xb = {"l": [], "r": []}
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out, live, (pl, pr) = tr.process(f)
        vw.write(out); n += 1; live2 += live == 2
        shown += (pl is not None and pr is not None)
        yb = h * Y_HOOD
        if pl is not None: xb["l"].append(pl[0] * yb + pl[1])
        if pr is not None: xb["r"].append(pr[0] * yb + pr[1])
    vw.release()
    jit = lambda a: float(np.mean(np.abs(np.diff(a)))) if len(a) > 1 else 0
    print(f"frames={n}")
    print(f"both lanes shown (live or remembered): {100*shown/n:.0f}%")
    print(f"both lanes live-detected this frame:   {100*live2/n:.0f}%")
    print(f"jitter (px/frame at bottom) left={jit(xb['l']):.2f} right={jit(xb['r']):.2f}")
