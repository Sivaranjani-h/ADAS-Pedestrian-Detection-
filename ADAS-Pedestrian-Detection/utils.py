"""
utils.py
--------
Reusable helpers shared across the project:
  - draw_detections(): renders bounding boxes + confidence labels
  - FPSTracker: rolling-average FPS counter (stable, not jumpy per-frame)
"""

import time
from collections import deque
from typing import List, Tuple

import cv2
import numpy as np

import config
from detector import Detection


def draw_detections(
    frame: np.ndarray,
    detections: List[Detection],
    distances_m: List[float] = None,
) -> np.ndarray:
    """
    Draw bounding boxes and labels for each detection.

    If distances_m is provided (one value per detection, in meters), the
    label includes the distance and the box turns red if the person is
    closer than config.NEAR_DISTANCE_M.
    """
    for i, det in enumerate(detections):
        distance_m = distances_m[i] if distances_m is not None else None
        is_near = distance_m is not None and distance_m < config.NEAR_DISTANCE_M
        box_color = (0, 0, 255) if is_near else config.BOX_COLOR

        cv2.rectangle(
            frame, (det.x1, det.y1), (det.x2, det.y2),
            box_color, config.BOX_THICKNESS,
        )

        if distance_m is not None:
            label_text = f"{det.label} {det.confidence * 100:.1f}% | {distance_m:.1f}m"
        else:
            label_text = f"{det.label} {det.confidence * 100:.1f}%"

        (text_w, text_h), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.FONT_THICKNESS
        )

        # Filled background behind the text so it stays readable over any scene
        label_y1 = max(det.y1 - text_h - 8, 0)
        cv2.rectangle(
            frame, (det.x1, label_y1), (det.x1 + text_w + 4, det.y1),
            box_color, -1,
        )
        cv2.putText(
            frame, label_text, (det.x1 + 2, det.y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE,
            (0, 0, 0), config.FONT_THICKNESS, cv2.LINE_AA,
        )

    return frame


class FPSTracker:
    """Rolling-average FPS counter using a sliding time window of recent frames."""

    def __init__(self, window_size: int = 30):
        self.timestamps = deque(maxlen=window_size)

    def tick(self) -> float:
        """Call once per frame. Returns the current rolling-average FPS."""
        now = time.time()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed

    def draw(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        fps = self.tick()
        cv2.putText(
            frame, f"FPS: {fps:.1f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, config.FPS_TEXT_COLOR, 2, cv2.LINE_AA,
        )
        return frame, fps
