# Hand Gesture Recognition

Real-time hand gesture recognition from a webcam, built for the IT159 Artificial Intelligence group assessment (International University, VNU-HCM).

The system tracks the hand with MediaPipe, normalises the 21 landmarks, classifies the gesture with an SVM, and maps gestures to computer actions (volume and slide control).

## Features

1. Hand detection and skeleton tracking (MediaPipe Hands, 21 landmarks)
2. Static gesture classification: fist, open palm, peace, thumbs up, OK, point
3. Real-time display of gesture, confidence, action and FPS
4. Gesture-to-action control: thumbs up / fist change the volume, peace / open palm switch slides
5. Data collection and retraining tools

## Results

| Evaluation | Result |
|---|---|
| Leave-one-person-out (4 participants), SVM | 97.10% mean accuracy |
| Speed | about 20-30 FPS at 640x480, CPU only (MacBook Air M4) |
| Dataset | 11,217 samples, 6 gestures, 4 participants |

Random-split accuracy is above 99%, but it is optimistic because neighbouring video frames are almost identical, so it is not used for model selection.

## Requirements

- Python 3.11 (MediaPipe and TensorFlow often fail on newer versions)
- A webcam
- macOS for the gesture actions (they use AppleScript). Recognition itself runs on any system supported by MediaPipe.

## Installation

```bash
git clone https://github.com/quocvinhtkd-lab/hand-gesture.git
cd hand-gesture
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the real-time application (press ESC to quit):

```bash
python app.py
```

On macOS, allow **Camera** access for your terminal (System Settings, Privacy & Security, Camera). To let gestures change the volume or press arrow keys, also allow **Accessibility**.

Gesture actions:

| Gesture | Action |
|---|---|
| thumbs up | volume +10 |
| fist | volume -10 |
| peace | next slide (right arrow) |
| open palm | previous slide (left arrow) |
| OK, point | recognised and displayed, no action |

## Collect data and retrain

```bash
python collect.py your_name      # keys 0-5 choose the gesture, SPACE starts/stops recording, ESC quits
python train_final.py            # trains the SVM on all data and saves models/svm.pkl
```

Evaluation scripts:

```bash
python train.py                  # random split, four classifiers, plots in results/
python eval_cross_person.py      # leave-one-person-out evaluation
python cm_svm.py                 # confusion matrices of the SVM per held-out person
python ablation.py               # 3D (x, y, z) versus 2D (x, y) features
```

## Project structure

```
app.py                  real-time recognition and actions
collect.py              record labelled samples to data/gestures.csv
utils.py                gesture list and landmark normalisation
train.py                random-split training and comparison of 4 models
train_final.py          final SVM trained on all participants
eval_cross_person.py    leave-one-person-out evaluation
cm_svm.py               SVM confusion matrices
ablation.py             depth-coordinate ablation
test_camera.py          quick webcam and MediaPipe check
data/                   dataset (landmark vectors, no images)
models/                 trained models
results/                figures and result tables
```

## Method in short

Webcam frame, MediaPipe landmarks, normalisation (wrist as origin, scale by the largest 2D distance, mirror left hand), 63-dimensional vector, SVM, confidence threshold 0.85, 7-frame majority vote, 1.2 s cooldown, action.

## Limitations

Only 4 participants, static gestures, one hand, indoor lighting. Fist can be misclassified as thumbs up for some people. Actions are macOS-specific.

## Libraries

MediaPipe, OpenCV, scikit-learn, NumPy, pandas, matplotlib, seaborn.
