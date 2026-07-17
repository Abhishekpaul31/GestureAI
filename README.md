# GestureAI — Real-Time Hand Gesture Recognition & Media Control System

Recognizes hand gestures from a live webcam feed and uses them to control your system
(volume, mute, play/pause) in real time, using MediaPipe hand landmarks + a RandomForest classifier.

## How it works
1. **collect_data.py** — capture your own labeled hand landmark data via webcam.
2. **train_model.py** — train a RandomForest classifier on that data.
3. **main_app.py** — run live recognition; recognized gestures trigger real actions.
4. **hand_tracker.py** — shared helper that does the actual hand detection, used by both collect_data.py and main_app.py.

> **Note:** This project uses MediaPipe's current Tasks API (`mp.tasks.vision.HandLandmarker`).
> Older tutorials you may find online use `mp.solutions.hands`, which has been removed from
> recent MediaPipe releases — if you copy code from an older guide, it will fail with
> `AttributeError: module 'mediapipe' has no attribute 'solutions'`. The scripts here already
> use the current API, and will auto-download a small model file (`hand_landmarker.task`,
> ~7MB) into the project folder the first time you run them.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Step 1 — Collect data** (repeat for each gesture, aim for 150-200+ samples each):
```bash
python collect_data.py
```
Press 1-7 to pick a gesture label, SPACE to start/stop recording samples, ESC to quit.

**Step 2 — Train the model:**
```bash
python train_model.py
```
This prints accuracy and a classification report, and saves `gesture_model.pkl`.

**Step 3 — Run the live app:**
```bash
python main_app.py
```
Show a gesture to your webcam and hold it steady for it to trigger an action.

## Default gesture -> action mapping
| Gesture | Action |
|---|---|
| thumbs_up | Volume up |
| thumbs_down | Volume down |
| open_palm | Mute |
| peace | Play/pause media |
| fist, point, ok | Reserved — extend `ACTION_MAP` in main_app.py |

## Ways to make this project stand out further
- **Add a virtual mouse mode**: use the index fingertip landmark position to move the
  cursor, and a pinch gesture (thumb+index distance) to click. This is the single
  most "wow" addition recruiters respond to in demos.
- **Swap RandomForest for a small neural net (MLP or 1D-CNN)** on the same landmark
  features once you have more data — good talking point on model comparison/tradeoffs.
- **Sign language angle**: retrain gestures as ASL alphabet letters instead of media
  controls — turns this into an accessibility project, which is a strong narrative for
  interviews (and pairs well with a public-service/social-impact angle).
- **Deploy a demo**: wrap `main_app.py`'s prediction logic in a small Streamlit app so
  people can try it without installing anything locally — great for a LinkedIn post
  with a live link.
- **Log a confusion matrix / accuracy chart** into the repo (train_model.py already
  prints one) — recruiters like seeing you evaluate, not just build.
- **Record a 20-30 second demo GIF/video** for your README and LinkedIn — this project
  is much more convincing shown than described.

## Resume bullet point (starting point, edit to match what you actually build)
"Built a real-time hand gesture recognition system (MediaPipe, OpenCV, scikit-learn)
that classifies hand gestures from webcam input with ~95% accuracy and maps them to
live system controls (volume, media playback) using a custom-collected dataset and a
RandomForest classifier."

## Notes
- `pyautogui` volume/media keys work best on Windows/Linux; on macOS you may need to
  swap in `osascript` calls for volume control (ask if you want that variant).
- Keep your webcam lighting consistent between data collection and live use — hand
  landmark detection is sensitive to lighting/background.
