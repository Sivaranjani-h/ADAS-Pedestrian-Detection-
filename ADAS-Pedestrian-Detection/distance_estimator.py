"""
distance_estimator.py
----------------------
Monocular distance estimation using the pinhole camera model.

We only have ONE camera (no stereo pair, no depth sensor), so we can't
measure true depth directly. Instead we exploit a simple geometric fact:
an object of known real-world size appears smaller in the image the
farther away it is from the camera.

Pinhole camera model formula:

    distance = (real_height * focal_length) / pixel_height

Where:
    real_height   = average human height in the real world (constant, cm)
    focal_length  = the camera's focal length in pixels — device-specific,
                     found via the one-time calibration in calibrate.py
    pixel_height  = height of the detected bounding box in the image (px)

Limitations (worth noting in your project report):
    - Assumes the person is standing upright and fully visible head-to-foot
    - Accuracy depends on how close the person's real height is to the
      170cm average assumption (children, unusually tall/short people will
      be off)
    - Partially occluded people (e.g. only upper body visible) will
      produce inaccurate (usually overestimated closeness) results
"""

import config


def estimate_distance_cm(bbox_pixel_height: int) -> float:
    """Estimate distance to a detected person in centimeters."""
    if bbox_pixel_height <= 0:
        return float("inf")
    return (config.KNOWN_PERSON_HEIGHT_CM * config.FOCAL_LENGTH_PX) / bbox_pixel_height


def estimate_distance_m(bbox_pixel_height: int) -> float:
    """Estimate distance to a detected person in meters."""
    return estimate_distance_cm(bbox_pixel_height) / 100.0
