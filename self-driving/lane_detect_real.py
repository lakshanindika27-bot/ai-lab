import sys
import cv2
import numpy as np


def region_of_interest(edges):
    h, w = edges.shape
    mask = np.zeros_like(edges)
    poly = np.array([[(int(w * 0.08), int(h * 0.52)), (int(w * 0.30), int(h * 0.42)),
                      (int(w * 0.60), int(h * 0.42)), (int(w * 0.80), int(h * 0.50))]], np.int32)
    cv2.fillPoly(mask, poly, 255)
    return cv2.bitwise_and(edges, mask)


def average_lane(lines, h, side):
    """Average all segments of one side into a single line."""
    xs, ys = [], []
    for x1, y1, x2, y2 in lines:
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.4:  # ignore near-horizontal lines
            continue
        if (side == "left" and slope < 0) or (side == "right" and slope > 0):
            xs += [x1, x2]
            ys += [y1, y2]
    if len(xs) < 2:
        return None
    m, b = np.polyfit(ys, xs, 1)  # x = m*y + b
    y_top, y_bot = int(h * 0.43), int(h * 0.52)
    return (int(m * y_bot + b), y_bot, int(m * y_top + b), y_top)


def detect_lanes(img):
    h = img.shape[0]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 100)
    roi = region_of_interest(edges)
    raw = cv2.HoughLinesP(roi, 1, np.pi / 180, 30, minLineLength=30, maxLineGap=60)
    out = img.copy()
    found = 0
    if raw is not None:
        segs = np.asarray(raw).reshape(-1, 4)
        for side in ("left", "right"):
            lane = average_lane(segs, h, side)
            if lane:
                cv2.line(out, lane[:2], lane[2:], (0, 255, 0), 8)
                found += 1
    return out, found


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "road.jpg"
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read {path}. Put the photo in this folder.")
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    result, found = detect_lanes(img)
    cv2.imwrite("road_output.jpg", result)
    print(f"Lanes found: {found} of 2")
    print("Saved road_output.jpg")
