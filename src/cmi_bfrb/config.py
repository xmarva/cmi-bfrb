"""Paths and competition constants."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("CMI_ROOT", Path.cwd()))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

BFRB = (
    "Above ear - pull hair",
    "Cheek - pinch skin",
    "Eyebrow - pull hair",
    "Eyelash - pull hair",
    "Forehead - pull hairline",
    "Forehead - scratch",
    "Neck - pinch skin",
    "Neck - scratch",
)
NON_BFRB = (
    "Drink from bottle/cup",
    "Feel around in tray and pull out an object",
    "Glasses on/off",
    "Pinch knee/leg skin",
    "Pull air toward your face",
    "Scratch knee/leg skin",
    "Text on phone",
    "Wave hello",
    "Write name in air",
    "Write name on leg",
)
GESTURES = BFRB + NON_BFRB  # class index == position; the first 8 classes are the BFRB targets
N_BFRB = len(BFRB)
ORIENTATIONS = (
    "Lie on Back",
    "Lie on Side - Non Dominant",
    "Seated Lean Non Dom - FACE DOWN",
    "Seated Straight",
)
GESTURE_PHASE = "Performs gesture"

ACC = ("acc_x", "acc_y", "acc_z")
ROT = ("rot_w", "rot_x", "rot_y", "rot_z")
THM = tuple(f"thm_{i}" for i in range(1, 6))
TOF = tuple(f"tof_{i}_v{j}" for i in range(1, 6) for j in range(64))

# Found in EDA: these two wore the device rotated by 180 degrees around the forearm-normal axis.
UPSIDE_DOWN = ("SUBJ_019262", "SUBJ_045235")

MAX_LEN = 128  # covers ~95 % of sequences; longer ones keep their tail, where the gesture is
N_FOLDS = 5
SEED = 42
