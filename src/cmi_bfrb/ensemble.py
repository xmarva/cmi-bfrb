"""Blend the models of each sensor mode and report subject-safe out-of-fold scores.

python -m cmi_bfrb.ensemble

Blend weights are cross-fitted: the weights applied to a fold are estimated on the other folds only,
so the reported ensemble score does not profit from tuning on its own labels.
"""

import json

import numpy as np
from scipy.optimize import minimize

from . import config as C
from .data import load_meta
from .metric import score, score_modes

FAMILIES = {"imu": ("nn_imu", "gbm_imu"), "full": ("nn_full", "gbm_full", "nn_imu", "gbm_imu")}


def load_family(name: str) -> tuple[np.ndarray, int]:
    """Average the OOF probabilities of all seeds of one model family."""
    paths = sorted(C.ARTIFACTS.glob(f"oof_{name}.npz")) or sorted(C.ARTIFACTS.glob(f"oof_{name}_s*.npz"))
    if not paths:
        raise FileNotFoundError(f"no OOF predictions for {name}; train it first")
    return np.mean([np.load(p)["oof"] for p in paths], axis=0), len(paths)


def fit_weights(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Convex weights minimising log-loss of the averaged probabilities. probs: (M, N, K)"""
    p = probs[:, np.arange(len(y)), y]

    def loss(logit):
        w = np.exp(logit - logit.max())
        return -np.log(np.maximum((w / w.sum()) @ p, 1e-9)).mean()

    z = minimize(loss, np.zeros(len(probs)), method="Nelder-Mead", options={"maxiter": 2000}).x
    w = np.exp(z - z.max())
    return w / w.sum()


def decide(p: np.ndarray) -> np.ndarray:
    """Pick BFRB vs non-BFRB from the summed group probabilities first, then the gesture inside the group."""
    bfrb, other = p[:, : C.N_BFRB], p[:, C.N_BFRB :]
    is_bfrb = bfrb.sum(1) >= other.sum(1)
    return np.where(is_bfrb, bfrb.argmax(1), C.N_BFRB + other.argmax(1))


def crossfit_blend(probs: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    out = np.zeros_like(probs[0])
    for k in np.unique(fold):
        w = fit_weights(probs[:, fold != k], y[fold != k])
        out[fold == k] = np.tensordot(w, probs[:, fold == k], 1)
    return out


def subject_bootstrap(y, pf, pi, subject, n: int = 500) -> list[float]:
    """95 % interval of the mixed score when participants, not sequences, are resampled."""
    rng = np.random.default_rng(C.SEED)
    rows = [np.flatnonzero(subject == s) for s in np.unique(subject)]
    draws = []
    for _ in range(n):
        i = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
        draws.append(score_modes(y[i], pf[i], pi[i])["mixed"]["score"])
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def flip_ablation(y: np.ndarray, subject: np.ndarray) -> dict:
    """Seed-0 networks with and without the upside-down augmentation, if both runs are available."""
    flipped = np.isin(subject, C.UPSIDE_DOWN)
    out = {}
    for label, folder in (("without", C.ARTIFACTS / "ablation_noflip"), ("with", C.ARTIFACTS)):
        for mode in ("imu", "full"):
            path = folder / f"oof_nn_{mode}_s0.npz"
            if path.exists():
                pred = decide(np.load(path)["oof"])
                out[f"{mode}/{label}"] = {
                    "upside_down": score(y[flipped], pred[flipped])["score"],
                    "others": score(y[~flipped], pred[~flipped])["score"],
                    "all": score(y, pred)["score"],
                }
    return out


def main() -> None:
    meta = load_meta()
    y, fold, subject = meta["y"].to_numpy(), meta["fold"].to_numpy(), meta["subject"].to_numpy()
    fam = {name: load_family(name) for name in FAMILIES["full"]}
    report: dict = {"single": {}, "seeds": {k: n for k, (_, n) in fam.items()}}
    for kind in ("gbm", "nn"):
        pf, pi = fam[f"{kind}_full"][0], fam[f"{kind}_imu"][0]
        report["single"][kind] = score_modes(y, decide(pf), decide(pi))

    blend, weights = {}, {}
    for mode, names in FAMILIES.items():
        probs = np.stack([fam[n][0] for n in names])
        blend[mode] = crossfit_blend(probs, y, fold)
        weights[mode] = dict(zip(names, map(float, fit_weights(probs, y)), strict=True))
    pf, pi = decide(blend["full"]), decide(blend["imu"])
    report["ensemble"] = score_modes(y, pf, pi)
    report["ensemble_plain_argmax"] = score_modes(y, blend["full"].argmax(1), blend["imu"].argmax(1))
    per_fold = [score_modes(y[fold == k], pf[fold == k], pi[fold == k]) for k in range(C.N_FOLDS)]
    report["ensemble_folds"] = {m: [f[m]["score"] for f in per_fold] for m in ("full", "imu", "mixed")}
    report["mixed_ci95_by_subject"] = subject_bootstrap(y, pf, pi, subject)
    report["flip_ablation"] = flip_ablation(y, subject)
    report["weights"] = weights
    C.METRICS.mkdir(parents=True, exist_ok=True)
    (C.METRICS / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (C.ARTIFACTS / "weights.json").write_text(json.dumps(weights, indent=2) + "\n")
    np.savez(C.ARTIFACTS / "oof_ensemble.npz", full=blend["full"], imu=blend["imu"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
