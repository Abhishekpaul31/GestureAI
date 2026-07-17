"""
main_app.py
Runs live gesture recognition on your webcam feed and triggers real media/
system actions based on the recognized gesture. Uses OS-level media keys via
pyautogui, so these work with Spotify, YouTube, VLC, or any other media
player that's currently focused/active -- not just one specific app.

Uses MediaPipe's current Tasks API (see hand_tracker.py) for hand detection.
Requires gesture_model.pkl (produced by train_model.py). Press ESC to quit.
"""

import cv2
import time
import os
import ctypes
import joblib
import pandas as pd
import pyautogui

from hand_tracker import create_landmarker, frame_to_mp_image, landmarks_to_row, draw_landmarks

MODEL_FILE = "gesture_model.pkl"
FEATURE_COLUMNS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

# pyautogui's "nexttrack"/"prevtrack" don't set the extended-key flag Windows
# expects for these two media keys, so most apps (including Spotify) silently
# ignore them even though playpause/volume work fine through the same library.
# Sending them directly via the Windows API with KEYEVENTF_EXTENDEDKEY fixes it.
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1


def send_media_key(vk_code):
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)


def open_spotify():
    # "spotify:" is the URI protocol Spotify's Windows installer registers.
    # os.startfile hands it to Windows, which opens/focuses the Spotify app
    # directly instead of relying on a generic media key.
    try:
        os.startfile("spotify:")
    except OSError:
        print("Could not open Spotify -- is it installed?")


# Map each gesture to a media/system action. These use standard OS media
# keys, so they control whichever media player (Spotify, YouTube, VLC, etc.)
# currently has focus -- not just one specific app.
ACTION_MAP = {
    "thumbs_up": lambda: pyautogui.press("volumeup"),
    "thumbs_down": lambda: pyautogui.press("volumedown"),
    "open_palm": lambda: pyautogui.press("volumemute"),
    "peace": lambda: pyautogui.press("playpause"),
    "point": open_spotify,
    "fist": lambda: send_media_key(VK_MEDIA_NEXT_TRACK),
    "ok": lambda: send_media_key(VK_MEDIA_PREV_TRACK),
}

COOLDOWN_SECONDS = 1.0        # minimum time between repeated actions
STABLE_FRAMES_REQUIRED = 15   # gesture must be held steady (~0.5s) before it fires


def main():
    model = joblib.load(MODEL_FILE)
    cap = cv2.VideoCapture(0)
    landmarker = create_landmarker(num_hands=1)

    start_time = time.time()
    last_action_time = 0.0
    last_gesture = None
    stable_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = frame_to_mp_image(rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        gesture = "none"
        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, hand_landmarks)

            row = landmarks_to_row(hand_landmarks)
            row_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
            gesture = model.predict(row_df)[0]

            if gesture == last_gesture:
                stable_count += 1
            else:
                stable_count = 0
            last_gesture = gesture

            now = time.time()
            if (
                stable_count == STABLE_FRAMES_REQUIRED
                and gesture in ACTION_MAP
                and now - last_action_time > COOLDOWN_SECONDS
            ):
                ACTION_MAP[gesture]()
                last_action_time = now

        cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Gesture Control", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
