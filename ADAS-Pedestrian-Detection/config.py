"""
config.py
---------
Centralized configuration for the ADAS Pedestrian Detection System.
Tune the system by editing values here instead of hunting through
the codebase.
"""

# --- Model Settings ---
MODEL_PATH = "yolov8n.pt"       # Nano model: fastest variant, best for real-time
CONFIDENCE_THRESHOLD = 0.45     # Minimum confidence to accept a detection
IOU_THRESHOLD = 0.45            # Non-max suppression IoU threshold

# COCO class ID 0 = "person". We only care about pedestrians.
TARGET_CLASSES = [0]

# --- Camera Settings ---
CAMERA_INDEX = 0                # Default webcam (change if you have multiple cameras)
FRAME_WIDTH = 480
FRAME_HEIGHT = 360

# --- Performance Settings ---
TARGET_FPS = 20                 # Minimum FPS goal for Phase 1
INFERENCE_IMG_SIZE = 416        # YOLO inference resolution (lower = faster, less accurate)
                                 # Try 320 if still below target, or 640 if you have a GPU

# Frame skipping: run YOLO detection every Nth frame, reuse the last known
# boxes on the frames in between. Since a person barely moves between two
# frames a fraction of a second apart, this looks smooth while cutting the
# AI workload significantly. Set to 1 to disable (detect every frame).
DETECT_EVERY_N_FRAMES = 2

# --- Distance Estimation Settings (Phase 2) ---
# Average human height used for the pinhole-camera distance formula.
# Individual accuracy varies (kids, very tall/short people), but this is
# a reasonable population average for a demo system.
KNOWN_PERSON_HEIGHT_CM = 170.0

# Focal length of YOUR webcam in pixels. This is NOT a guess — it must be
# calibrated per device. Run `python calibrate.py` and paste the printed
# value here. Until calibrated, distance readings will be inaccurate.
FOCAL_LENGTH_PX = 700.0  # placeholder — replace after running calibrate.py

# If a detected pedestrian is estimated closer than this, the bounding box
# turns red as a simple visual proximity warning.
NEAR_DISTANCE_M = 1.5

# --- Display Settings ---
BOX_COLOR = (0, 255, 0)         # Green boxes for detected pedestrians (BGR)
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2
FPS_TEXT_COLOR = (0, 255, 255)  # Yellow
COUNT_TEXT_COLOR = (255, 255, 0)
WINDOW_NAME = "ADAS Pedestrian Detection - Phase 1"
