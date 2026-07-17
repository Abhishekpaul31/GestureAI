"""
collect_data.py
Collects hand landmark data from your webcam for training a gesture classifier.
Uses MediaPipe's current Tasks API (see hand_tracker.py) for hand detection.

Controls:
  1-7   -> select gesture label (see GESTURES list below)
  SPACE -> start/stop collecting samples for the selected label
  ESC   -> quit

Output: gesture_data.csv (21 landmarks x,y,z + label per row)
"""

import cv2
import csv
import os
import time

from hand_tracker import create_landmarker, frame_to_mp_image, landmarks_to_row, draw_landmarks

GESTURES = ["fist", "open_palm", "thumbs_up", "thumbs_down", "peace", "point", "ok"]
DATA_FILE = "gesture_data.csv"


def main():
    cap = cv2.VideoCapture(0)
    landmarker = create_landmarker(num_hands=1)

    current_label = None
    collecting = False
    sample_count = 0
    start_time = time.time()

    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            header = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
            writer.writerow(header + ["label"])

    print("Gestures:", GESTURES)
    print("Press number key (1-7) to select gesture, SPACE to start/stop collecting, ESC to quit.")
    print("Aim for at least 150-200 samples per gesture, from a few different angles/distances.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = frame_to_mp_image(rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, hand_landmarks)

            if collecting and current_label:
                row = landmarks_to_row(hand_landmarks)
                with open(DATA_FILE, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(row + [current_label])
                sample_count += 1

        status = f"Label: {current_label} | Collecting: {collecting} | Samples this session: {sample_count}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE toggles collecting
            collecting = not collecting
            sample_count = 0
        elif ord("1") <= key <= ord("7"):
            idx = key - ord("1")
            if idx < len(GESTURES):
                current_label = GESTURES[idx]
                collecting = False
                sample_count = 0

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
