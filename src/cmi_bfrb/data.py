"""Build model-ready arrays from the competition CSV files.

python -m cmi_bfrb.data
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .features import imu_features, optical_features
from .signals import IMU_CHANNELS, Sequence, process

TOF_NAN = 255


def load_train() -> pl.DataFrame:
    """Training table as float32 parquet (converted from CSV on first use)."""
    path = C.PROCESSED / "train.parquet"
    if not path.exists():
        C.PROCESSED.mkdir(parents=True, exist_ok=True)
        dtypes = {c: pl.Float32 for c in (*C.ACC, *C.ROT, *C.THM, *C.TOF)}
        pl.read_csv(C.RAW / "train.csv", schema_overrides=dtypes).write_parquet(path)
    return pl.read_parquet(path)


def frame_to_sequence(df: pl.DataFrame, left_handed: bool, upside_down: bool = False) -> Sequence:
    def block(cols):
        return df.select(pl.col(cols).cast(pl.Float64)).to_numpy()

    return process(block(C.ACC), block(C.ROT), block(C.THM), block(C.TOF), left_handed, upside_down)


def pad(s: Sequence) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Right-align a sequence in a MAX_LEN window, keeping its tail; ToF is packed into uint8."""
    n = min(len(s.imu), C.MAX_LEN)
    imu = np.zeros((C.MAX_LEN, len(IMU_CHANNELS)), np.float32)
    thm = np.full((C.MAX_LEN, 5), np.nan, np.float32)
    tof = np.full((C.MAX_LEN, 5, 8, 8), TOF_NAN, np.uint8)
    imu[-n:], thm[-n:] = s.imu[-n:], s.thm[-n:]
    t = s.tof[-n:]
    tof[-n:] = np.where(np.isnan(t), TOF_NAN, np.round(np.nan_to_num(t) * 254)).astype(np.uint8)
    return imu, thm, tof, n


def _worker(args) -> dict:
    frames, left, flip = args
    rows, feats = [], []
    for df in frames:
        s = frame_to_sequence(df, left, flip)
        phase = np.zeros(C.MAX_LEN, np.float32)
        gesture = (df["behavior"] == C.GESTURE_PHASE).to_numpy()[-C.MAX_LEN :]
        phase[-len(gesture) :] = gesture
        rows.append((*pad(s), phase))
        feats.append(imu_features(s) | optical_features(s))
    arrays = [np.stack(a) for a in zip(*rows, strict=True)]
    names = list(feats[0])
    return dict(zip(("imu", "thm", "tof", "length", "phase"), arrays, strict=True)) | {
        "X": np.array([[f[k] for k in names] for f in feats], np.float32),
        "names": names,
    }


def _process_all(groups: list[list[pl.DataFrame]], left: list[bool], flip: bool) -> dict:
    with ProcessPoolExecutor(max_workers=5) as pool:
        parts = list(pool.map(_worker, [(g, lh, flip) for g, lh in zip(groups, left, strict=True)]))
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("imu", "thm", "tof", "length", "phase", "X")}
    return out | {"names": np.array(parts[0]["names"])}


def build() -> None:
    t0 = time.time()
    df = load_train()
    demo = pl.read_csv(C.RAW / "train_demographics.csv")
    left = dict(zip(demo["subject"], demo["handedness"] == 0, strict=True))
    by_subject = df.sort("subject", "sequence_id", "sequence_counter").partition_by(
        "subject", as_dict=True, maintain_order=True
    )
    subjects = [k[0] for k in by_subject]
    groups = [g.partition_by("sequence_id", maintain_order=True) for g in by_subject.values()]
    meta = pl.concat([s.select("sequence_id", "subject", "gesture", "orientation").head(1) for g in groups for s in g])
    y = np.array([C.GESTURES.index(g) for g in meta["gesture"]])
    fold = np.full(len(y), -1)
    splitter = StratifiedGroupKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, va) in enumerate(splitter.split(y, y, meta["subject"].to_numpy())):
        fold[va] = k
    meta = meta.with_columns(
        pl.Series("y", y),
        pl.Series("orientation_id", [C.ORIENTATIONS.index(o) for o in meta["orientation"]]),
        pl.Series("fold", fold),
    )
    meta.write_parquet(C.PROCESSED / "meta.parquet")

    np.savez(C.PROCESSED / "sequences.npz", **_process_all(groups, [left[s] for s in subjects], False))
    # Corrected copies of the upside-down recordings. Only training folds may use them: on the hidden
    # test set nobody tells us who wore the device the wrong way round.
    idx = [i for i, s in enumerate(subjects) if s in C.UPSIDE_DOWN]
    fixed = _process_all([groups[i] for i in idx], [left[subjects[i]] for i in idx], True)
    rows = np.flatnonzero(meta["subject"].is_in(list(C.UPSIDE_DOWN)).to_numpy())
    np.savez(C.PROCESSED / "sequences_fixed.npz", rows=rows, **fixed)
    summary = {"sequences": len(y), "subjects": len(subjects), "features": len(fixed["names"]),
               "fold_sizes": np.bincount(fold).tolist()}  # fmt: skip
    print(json.dumps(summary), f"{time.time() - t0:.0f}s")


def load_meta() -> pl.DataFrame:
    return pl.read_parquet(C.PROCESSED / "meta.parquet")


def load_arrays(*keys: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (as recorded, with upside-down subjects corrected) versions of the requested arrays."""
    raw, fix = np.load(C.PROCESSED / "sequences.npz"), np.load(C.PROCESSED / "sequences_fixed.npz")
    recorded = {k: raw[k] for k in keys}
    corrected = {k: v.copy() for k, v in recorded.items()}
    for k in keys:
        corrected[k][fix["rows"]] = fix[k]
    return recorded, corrected


if __name__ == "__main__":
    build()
