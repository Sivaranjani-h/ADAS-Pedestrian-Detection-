"""
main.py
-------
Phase 1 entry point for the ADAS Pedestrian Detection System.

Pipeline: webcam frame -> YOLOv8 detection -> draw boxes + confidence
          -> overlay FPS -> display window.

Controls:
    q  -  quit the application

Run:
    python main.py
"""

import sys

import cv2

import config
from detector import PedestrianDetector
from distance_estimator import estimate_distance_m
from utils import draw_detections, FPSTracker


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    # On Windows, the default MSMF backend is often unreliable and throws
    # "can't grab frame" errors on some webcams/drivers. CAP_DSHOW
    # (DirectShow) is generally more stable. This has no effect on
    # Mac/Linux since cv2 ignores backend flags it doesn't support there.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {index}. "
              f"Check that a webcam is connected and not in use by another app.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    print("[INFO] Loading YOLOv8 model (this may download weights on first run)...")
    detector = PedestrianDetector()

    print("[INFO] Opening webcam...")
    cap = open_camera(config.CAMERA_INDEX, config.FRAME_WIDTH, config.FRAME_HEIGHT)

    fps_tracker = FPSTracker()

    # Frame-skipping state: we keep the last known detections and reuse
    # them on frames where we skip running YOLO, so the display still
    # updates every frame (smooth video) even though the AI runs less often.
    frame_count = 0
    last_detections = []

    print("[INFO] Starting detection loop. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame from webcam. Exiting.")
            break

        frame_count += 1
        if frame_count % config.DETECT_EVERY_N_FRAMES == 0:
            last_detections = detector.detect(frame)
        detections = last_detections

        distances_m = [estimate_distance_m(det.y2 - det.y1) for det in detections]

        frame = draw_detections(frame, detections, distances_m)
        frame, fps = fps_tracker.draw(frame)

        cv2.putText(
            frame, f"Pedestrians: {len(detections)}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COUNT_TEXT_COLOR, 2, cv2.LINE_AA,
        )

        if fps and fps < config.TARGET_FPS:
            cv2.putText(
                frame, "LOW FPS", (config.FRAME_WIDTH - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
            )

        cv2.imshow(config.WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quit signal received.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
