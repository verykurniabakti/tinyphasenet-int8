"""Constants of the window-level protocol (copied from eksperimen_phasenet_z_v2/config.py, only what the evaluation uses).

The values must stay identical to the legacy file: the trained models and all reported numbers depend on them.
Locations of the legacy data arrays and results come from `paths` (configs/paths.json).
"""
import os

from . import paths

# --- Locations (legacy experiment folder until the arrays are migrated) ---
DATA_DIR = os.path.join(paths.LEGACY_EXPERIMENT_DIR, 'data')        # large arrays (not in git)
RESULTS_DIR = os.path.join(paths.LEGACY_EXPERIMENT_DIR, 'results')  # metrics, logs, thresholds
MODEL_DIR = paths.MODELS_DIR

SEED = 42

# --- STEAD subset ---
STEAD_NPTS = 6000

# --- Window and labels (PhaseNet: Zhu and Beroza 2019, GJI 216:261-273) ---
FS = 100.0
WINDOW = 3072                  # 30.72 s, divisible by 4^4
# The P onset in STEAD is always at sample 400-1000 of the trace, so the P position inside the window is limited to this
# range for every set (train/val/test, STEAD/INSTANCE), so that the P position is not a source of domain shift.
P_POS_MIN = 50
P_POS_MAX = 1000
LABEL_SIGMA = 10               # 0.1 s at 100 Hz, as in PhaseNet
# Input preprocessing at evaluation: STEAD waveforms are already band-passed 1-45 Hz by their authors; the same causal
# filter is applied to the full trace of every evaluation set before the z-score.
PREFILTER_HZ = (1.0, 45.0)
PREFILTER_ORDER = 4

# --- Training ---
BATCH_SIZE = 64
