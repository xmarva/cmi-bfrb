"""Re-score the original XGBoost baseline under progressively more honest protocols.

The feature code is executed straight from the training notebook, so what is
measured here is the published baseline and not a re-implementation of it.

    python scripts/audit_baseline.py features   # ~minutes, multiprocess
    python scripts/audit_baseline.py score
"""

import contextlib
import io
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "training" / "bfrb-xgboost-hyperparameters-training.ipynb"
CACHE = ROOT / "data" / "processed" / "baseline_features.npz"
OUT = ROOT / "reports" / "metrics" / "baseline_audit.json"
N_FOLDS = 5

warnings.filterwarnings("ignore")


def notebook_namespace() -> dict:
    """Execute the baseline notebook's definitions, stopping before it starts training."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    definitions, marker, _ = source.partition("\nif TRAIN_MODE:")
    if not marker:
        raise RuntimeError("baseline notebook layout changed: 'if TRAIN_MODE:' not found")
    ns: dict = {}
    exec(compile(definitions, str(NOTEBOOK), "exec"), ns)
    return ns


def _chunk_features(args):
    ids, imu_only = args
    ns = notebook_namespace()
    df = pd.read_parquet(ROOT / "data/processed/train.parquet", filters=[("sequence_id", "in", ids)])
    if imu_only:
        df.loc[:, [c for c in df if c.startswith(("thm_", "tof_"))]] = np.nan
    with contextlib.redirect_stdout(io.StringIO()):
        X, y, seq = ns["extract_features_from_dataframe"](df, is_training=True)
    subject = df.groupby("sequence_id")["subject"].first().loc[seq].to_numpy()
    return X.to_numpy(dtype=np.float64), np.asarray(y), np.asarray(seq), subject


def build_features() -> None:
    ids = pd.read_parquet(ROOT / "data/processed/train.parquet", columns=["sequence_id"])
    ids = np.sort(ids["sequence_id"].unique())
    chunks = [c.tolist() for c in np.array_split(ids, 48)]
    out = {}
    with Pool(5) as pool:
        for name, imu_only in (("full", False), ("imu", True)):
            parts = pool.map(_chunk_features, [(c, imu_only) for c in chunks], chunksize=1)
            X, y, seq, subject = (np.concatenate(p) for p in zip(*parts, strict=True))
            # The notebook label-encodes subjects over the frame it is given; redo it globally.
            X[:, -3] = np.unique(subject, return_inverse=True)[1]
            out[f"X_{name}"] = X
    np.savez_compressed(CACHE, y=y.astype(str), seq=seq.astype(str), subject=subject.astype(str), **out)
    print("saved", CACHE, out["X_full"].shape)


def score() -> None:
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    ns = notebook_namespace()
    d = np.load(CACHE)
    y, subject = d["y"], d["subject"]
    g2c, c2g = ns["create_gesture_mapping"](y)
    y_enc = np.array([g2c[g] for g in y])
    rows = {}
    for split in ("random", "by_subject"):
        if split == "random":
            folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(y_enc, y_enc)
        else:
            folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42).split(y_enc, y_enc, subject)
        oof = {"full": np.empty_like(y), "imu": np.empty_like(y)}
        for tr, va in folds:
            with contextlib.redirect_stdout(io.StringIO()):
                model, scaler = ns["train_model"](pd.DataFrame(d["X_full"][tr]), y[tr], g2c, c2g)
            for mode in oof:
                oof[mode][va] = ns["predict_with_model"](model, scaler, c2g, d[f"X_{mode}"][va])
        for mode, pred in oof.items():
            rows[f"{split}/{mode}"] = ns["calculate_competition_score"](y, pred)
        rows[f"{split}/mixed"] = ns["calculate_competition_score"](
            np.concatenate([y, y]), np.concatenate([oof["full"], oof["imu"]])
        )
    rows = {k: dict(zip(("score", "binary_f1", "macro_f1"), map(float, v), strict=True)) for k, v in rows.items()}
    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    {"features": build_features, "score": score}[sys.argv[1]]()
