"""
hand_tracker.py
Shared helper for hand landmark detection using MediaPipe's Tasks API
(mp.tasks.vision.HandLandmarker). Older tutorials use mp.solutions.hands,
which has been removed from recent MediaPipe releases -- this module uses
the current replacement API instead.

On first run, this automatically downloads the required hand_landmarker.task
model file (~7MB) into the project folder.
"""

import os
import urllib.request
import cv2
import mediapipe as mp

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-point hand connections, used for drawing the skeleton overlay
# (mp.solutions.drawing_utils also lived under the removed API, so we draw
# manually with OpenCV instead).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


def ensure_model():
    """Downloads the hand landmark model file if it isn't already present."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task model (one-time, ~7MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


def create_landmarker(num_hands=1):
    """Creates a HandLandmarker configured for frame-by-frame video use."""
    ensure_model()
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return HandLandmarker.create_from_options(options)


def frame_to_mp_image(frame_rgb):
    """Wraps an RGB numpy frame (from OpenCV) as a mediapipe.Image."""
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)


def landmarks_to_row(hand_landmarks):
    """Flattens a list of 21 landmarks into [x0,y0,z0, x1,y1,z1, ...]."""
    row = []
    for lm in hand_landmarks:
        row.extend([lm.x, lm.y, lm.z])
    return row


def draw_landmarks(frame, hand_landmarks):
    """Draws the hand skeleton onto an OpenCV BGR frame in-place."""
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
