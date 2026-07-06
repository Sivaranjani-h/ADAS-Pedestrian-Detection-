"""
calibrate.py
------------
One-time calibration script to find YOUR webcam's focal length in pixels.
This value is required for accurate distance estimation and is different
for every camera, so it can't be hardcoded generically.

HOW TO CALIBRATE:
    1. Measure out a known distance from your webcam using a tape measure
       (2 meters / 200cm is a good default — matches KNOWN_DISTANCE_CM below).
    2. If you use a different distance, update KNOWN_DISTANCE_CM to match.
    3. Run:  python calibrate.py
    4. Stand at that exact distance, fully visible head-to-foot in frame.
    5. Press 'c' to capture. It prints a calculated focal length.
    6. Copy that number into config.py -> FOCAL_LENGTH_PX.

You only need to do this once per webcam setup.
"""

import cv2

import config
from detector import PedestrianDetector

KNOWN_DISTANCE_CM = 200.0   # <-- set this to your actual measured distance


def main():
    print("[INFO] Loading YOLOv8 model...")
    detector = PedestrianDetector()

    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print(f"[INFO] Stand at exactly {KNOWN_DISTANCE_CM} cm from the camera, fully visible.")
    print("[INFO] Press 'c' to capture calibration, 'q' to cancel.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to read from webcam.")
            break

        detections = detector.detect(frame)
        for det in detections:
            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)

        cv2.putText(frame, "Press 'c' to capture, 'q' to cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Calibration", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            if not detections:
                print("[WARNING] No person detected — make sure you're fully in frame. Try again.")
                continue

            # If multiple people are in frame, use the largest box (most likely you)
            det = max(detections, key=lambda d: d.y2 - d.y1)
            pixel_height = det.y2 - det.y1

            focal_length = (pixel_height * KNOWN_DISTANCE_CM) / config.KNOWN_PERSON_HEIGHT_CM

            print(f"[RESULT] Bounding box height: {pixel_height}px")
            print(f"[RESULT] Calculated FOCAL_LENGTH_PX = {focal_length:.2f}")
            print("[ACTION] Copy this value into config.py -> FOCAL_LENGTH_PX")
            break

        elif key == ord('q'):
            print("[INFO] Calibration cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
