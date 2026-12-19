"""Loading, preprocessing, splitting and augmenting gesture recordings.

Recordings are CSV files written by `collect_data.py`:

    data/raw/<label>/<label>__<subject>__<timestamp>.csv

with a header row `ax,ay,az` followed by one accelerometer reading (in g)
per line. The subject id in the file name lets us validate on people the
model has never seen, which is how you catch "works on me, fails on my
colleague" before it happens on real hardware.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

from config import ACCEL_SCALE_G, DATA_DIR, LABELS, NUM_AXES, WINDOW_SIZE

FILENAME_RE = re.compile(
    r"^(?P<label>[a-z]+)__(?P<subject>[A-Za-z0-9-]+)__(?P<stamp>[0-9_]+)\.csv$"
)


# ---------------------------------------------------------------------------
# Reading and preprocessing
# ---------------------------------------------------------------------------

def read_recording(path: Path) -> np.ndarray:
    """Read one CSV recording into a (n, 3) float32 array, skipping bad rows."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if len(row) != NUM_AXES:
                continue
            try:
                rows.append([float(v) for v in row])
            except ValueError:
                continue
    return np.asarray(rows, dtype=np.float32).reshape(-1, NUM_AXES)


def fit_length(sample: np.ndarray, length: int = WINDOW_SIZE) -> np.ndarray:
    """Center-crop or edge-pad a recording to exactly `length` timesteps."""
    n = len(sample)
    if n == 0:
        return np.zeros((length, NUM_AXES), dtype=np.float32)
    if n >= length:
        start = (n - length) // 2
        return sample[start:start + length]
    pad = np.repeat(sample[-1:], length - n, axis=0)
    return np.concatenate([sample, pad])


def normalize_window(window: np.ndarray) -> np.ndarray:
    """Remove per-axis mean and scale. Must match fillInput() in the firmware."""
    return ((window - window.mean(axis=0)) / ACCEL_SCALE_G).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_dataset(data_dir: Path = DATA_DIR):
    """Load every recording under data_dir.

    Returns:
        X: (N, WINDOW_SIZE, NUM_AXES) float32, normalized
        y: (N,) int label indices into LABELS
        subjects: (N,) str subject ids
    """
    xs, ys, subjects = [], [], []
    skipped = 0
    for path in sorted(Path(data_dir).glob("*/*.csv")):
        match = FILENAME_RE.match(path.name)
        if not match or match["label"] not in LABELS:
            skipped += 1
            continue
        raw = read_recording(path)
        if len(raw) < WINDOW_SIZE * 0.8:
            print(f"warning: {path.name} has only {len(raw)} rows, skipping")
            skipped += 1
            continue
        xs.append(normalize_window(fit_length(raw)))
        ys.append(LABELS.index(match["label"]))
        subjects.append(match["subject"])

    if not xs:
        raise SystemExit(
            f"No recordings found in {data_dir}. Run collect_data.py first."
        )
    if skipped:
        print(f"Skipped {skipped} file(s) with unexpected names or too little data.")

    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(subjects)


def describe_dataset(y: np.ndarray, subjects: np.ndarray) -> None:
    counts = Counter(int(v) for v in y)
    print("Samples per class:")
    for i, label in enumerate(LABELS):
        print(f"  {label:<8} {counts.get(i, 0)}")
    print(f"Subjects: {', '.join(sorted(set(subjects.tolist())))}")
    missing = [LABELS[i] for i in range(len(LABELS)) if counts.get(i, 0) == 0]
    if missing:
        raise SystemExit(f"No recordings for class(es): {', '.join(missing)}")


def split_dataset(X, y, subjects, val_subjects=None, val_fraction=0.2, seed=0):
    """Split into train/validation.

    With val_subjects, every recording from those people goes to validation,
    so the score reflects how the model does on someone it has never seen.
    Otherwise a stratified random split is used.
    """
    if val_subjects:
        val_mask = np.isin(subjects, list(val_subjects))
        unknown = set(val_subjects) - set(subjects.tolist())
        if unknown:
            raise SystemExit(f"Unknown subject id(s): {', '.join(sorted(unknown))}")
    else:
        rng = np.random.default_rng(seed)
        val_mask = np.zeros(len(y), dtype=bool)
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            n_val = max(1, int(round(len(idx) * val_fraction))) if len(idx) > 1 else 0
            val_mask[idx[:n_val]] = True

    if val_mask.all() or not val_mask.any():
        raise SystemExit("Split left train or validation empty; collect more data.")
    return X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def time_shift(window: np.ndarray, shift: int) -> np.ndarray:
    """Shift in time, padding with the edge value (no wrap-around)."""
    if shift == 0:
        return window
    if shift > 0:
        return np.concatenate([np.repeat(window[:1], shift, axis=0), window[:-shift]])
    s = -shift
    return np.concatenate([window[s:], np.repeat(window[-1:], s, axis=0)])


def augment(x, y, copies=2, rng=None, max_shift=20, noise_std=0.02,
            scale_range=(0.9, 1.1)):
    """Return the originals plus `copies` jittered versions of each window.

    Small time shifts, amplitude scaling and noise make the model less
    sensitive to how fast, how hard and exactly when a gesture is made.
    """
    rng = rng or np.random.default_rng()
    xs, ys = [x], [y]
    for _ in range(copies):
        out = np.empty_like(x)
        for i, w in enumerate(x):
            w = time_shift(w, int(rng.integers(-max_shift, max_shift + 1)))
            w = w * rng.uniform(*scale_range)
            w = w + rng.normal(0.0, noise_std, size=w.shape)
            out[i] = w - w.mean(axis=0)  # keep windows zero-mean, as at inference
        xs.append(out)
        ys.append(y)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_confusion_matrix(y_true, y_pred, labels=LABELS) -> None:
    n = len(labels)
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    width = max(len(l) for l in labels) + 2
    print("Confusion matrix (rows = true, columns = predicted):")
    print(" " * width + "".join(f"{l:>{width}}" for l in labels))
    for i, label in enumerate(labels):
        print(f"{label:<{width}}" + "".join(f"{v:>{width}}" for v in m[i]))
