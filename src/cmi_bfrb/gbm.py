"""LightGBM on engineered features, one model family per sensor mode.

python -m cmi_bfrb.gbm --mode imu
"""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from . import config as C
from .data import load_arrays, load_meta
from .features import is_optical
from .metric import score

PARAMS = dict(
    objective="multiclass",
    num_class=len(C.GESTURES),
    learning_rate=0.06,
    num_leaves=15,
    min_child_samples=15,
    feature_fraction=0.15,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    max_bin=127,
    verbosity=-1,
    seed=C.SEED,
)
ROUNDS = 350  # fixed: no early stopping on the validation fold, so OOF scores stay unbiased


def select_columns(names: np.ndarray, mode: str) -> np.ndarray:
    return np.array([mode == "full" or not is_optical(n) for n in names])


def run(mode: str, threads: int, folds: list[int]) -> None:
    recorded, corrected = load_arrays("X")
    names = np.load(C.PROCESSED / "sequences.npz")["names"]
    cols = select_columns(names, mode)
    X_va, X_tr = recorded["X"][:, cols], corrected["X"][:, cols]
    meta = load_meta()
    y, fold = meta["y"].to_numpy(), meta["fold"].to_numpy()
    C.ARTIFACTS.mkdir(exist_ok=True)
    oof = np.zeros((len(y), len(C.GESTURES)), np.float32)
    gain = np.zeros(cols.sum())
    for k in folds:
        t0 = time.time()
        tr, va = fold != k, fold == k
        ds = lgb.Dataset(X_tr[tr], y[tr], feature_name=list(names[cols]))
        model = lgb.train(PARAMS | {"num_threads": threads}, ds, ROUNDS)
        model.save_model(C.ARTIFACTS / f"gbm_{mode}_f{k}.txt")
        oof[va] = model.predict(X_va[va])
        gain += model.feature_importance("gain")
        print(f"gbm/{mode} fold {k}", {m: round(v, 4) for m, v in score(y[va], oof[va].argmax(1)).items()},
              f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
    if len(folds) == C.N_FOLDS:
        np.savez(C.ARTIFACTS / f"oof_gbm_{mode}.npz", oof=oof)
        order = np.argsort(-gain)[:40]
        top = {str(names[cols][i]): float(gain[i] / gain.sum()) for i in order}
        (C.METRICS / f"gbm_{mode}_importance.json").write_text(json.dumps(top, indent=2) + "\n")
        print(f"gbm/{mode} OOF", score(y, oof.argmax(1)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("imu", "full"), required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
    a = p.parse_args()
    run(a.mode, a.threads, a.folds)
