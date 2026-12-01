# Lane Detection (OpenCV)

Classical lane detection with temporal smoothing: local-contrast paint mask, Canny edges,
region-of-interest, probabilistic Hough transform, weighted line fit, and per-lane tracking
(exponential smoothing, short-term memory, outlier rejection).

## Results (32 s dashcam clip, 1949 frames, 596x336)

| Metric | Baseline (v1) | Tracked (v2) |
|---|---|---|
| Both lanes shown | 50% | 98% |
| Both lanes detected in the same frame | 50% | 70% |
| Line jitter, left (px/frame) | 18.1 | 2.9 |
| Line jitter, right (px/frame) | 10.6 | 1.8 |

Green = detected this frame, orange = remembered from earlier frames.

## Synthetic demo
| Input | Output |
|---|---|
| ![input](input.png) | ![output](output.png) |

## Run
```bash
pip install opencv-python-headless numpy
python lane_detect.py                       # synthetic demo
python lane_video2.py drive.mp4 out.mp4     # video, prints the metrics above
```

## Limitations
- ROI and horizon (`Y_HORIZON`, `Y_HOOD`) are tuned to one camera; other mounts need retuning.
- Lane changes are briefly rejected by the outlier filter.
- Fails on snow, heavy occlusion, or faint markings. Production systems use deep learning.
- The test video is licensed stock footage and is not included in this repo.

## Demo
[Watch the 3-minute demo video](PASTE_YOUTUBE_LINK_HERE)
