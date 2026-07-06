# ADAS Pedestrian Detection System — Phase 1

Real-time pedestrian detection from a webcam using YOLOv8 (Ultralytics) and OpenCV.

## Setup

```bash
pip install -r requirements.txt
```

On first run, `ultralytics` will automatically download `yolov8n.pt` (~6 MB).

## Run

```bash
python main.py
```

- Press **q** to quit.
- If FPS drops below the target (20, set in `config.py`), a red "LOW FPS" warning appears top-right.

## Project Structure

```
config.py      # All tunable settings (model, thresholds, camera, colors)
detector.py    # PedestrianDetector class — wraps YOLOv8 inference
utils.py       # Drawing helpers + rolling-average FPS tracker
main.py        # Entry point — capture/detect/draw loop
```

## Tuning for FPS

If you're below 20 FPS on your machine, try in `config.py`:
- Lower `INFERENCE_IMG_SIZE` (e.g. 480 or 416)
- Lower `FRAME_WIDTH` / `FRAME_HEIGHT`
- Confirm you're not accidentally running on CPU with a large model — `yolov8n.pt` is already the smallest

## Phase 1 Scope

- Webcam capture
- YOLOv8 person-class detection
- Bounding boxes + confidence score overlay
- Rolling FPS counter
- Pedestrian count display

**Not yet included** (future phases): distance/proximity estimation, collision warning logic, multi-object tracking, video file input, alert sounds, logging/data recording.
