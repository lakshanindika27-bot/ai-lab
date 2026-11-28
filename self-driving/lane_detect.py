import cv2
import numpy as np


def make_demo_road(w=960, h=540):
    """Synthetic road image (no download needed)."""
    img = np.full((h, w, 3), (90, 90, 90), np.uint8)
    cv2.line(img, (int(w * 0.15), h), (int(w * 0.43), int(h * 0.62)), (255, 255, 255), 12)
    cv2.line(img, (int(w * 0.85), h), (int(w * 0.57), int(h * 0.62)), (255, 255, 255), 12)
    return img


def region_of_interest(edges):
    h, w = edges.shape
    mask = np.zeros_like(edges)
    poly = np.array([[(0, h), (int(w * 0.42), int(h * 0.6)),
                      (int(w * 0.58), int(h * 0.6)), (w, h)]], np.int32)
    cv2.fillPoly(mask, poly, 255)
    return cv2.bitwise_and(edges, mask)


def detect_lanes(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    roi = region_of_interest(edges)
    lines = cv2.HoughLinesP(roi, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=80)
    out = img.copy()
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(out, (x1, y1), (x2, y2), (0, 255, 0), 5)
    return out, 0 if lines is None else len(lines)


if __name__ == "__main__":
    img = make_demo_road()
    result, n = detect_lanes(img)
    cv2.imwrite("input.png", img)
    cv2.imwrite("output.png", result)
    print(f"Lane line segments found: {n}")
    print("Saved input.png and output.png")
