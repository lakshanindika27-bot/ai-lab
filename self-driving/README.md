# Lane Detection (OpenCV)

Detects road lane lines using Canny edges, a region-of-interest mask, and a Hough transform.

| Input | Output |
|---|---|
| ![input](input.png) | ![output](output.png) |

## Run
```bash
pip install opencv-python-headless numpy
python lane_detect.py
```

Note: the demo uses a synthetic road image. Real photos need tuning.
