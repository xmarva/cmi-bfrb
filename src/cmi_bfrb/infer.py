"""Single-sequence inference, the way the competition's evaluation API calls it.

python -m cmi_bfrb.infer            # predicts data/raw/test.csv with the trained artifacts
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from . import config as C
from .data import frame_to_sequence, pad
from .ensemble import decide
from .features import imu_features, optical_features
from .nn import Data, GestureNet, predict


class Predictor:
    """Loads every fold model and blends them with the weights fitted on out-of-fold predictions.

    With ``fold`` set, only the models that did not train on that fold are loaded (used to check that
    this code path reproduces the out-of-fold predictions).
    """

    def __init__(self, artifacts: Path = C.ARTIFACTS, dev: str = "cpu", fold: int | None = None):
        # LightGBM and PyTorch may each bring their own OpenMP runtime, and on macOS the two deadlock once
        # both open parallel regions. One short sequence gains nothing from threads, so neither gets any.
        torch.set_num_threads(1)
        k = "*" if fold is None else fold
        self.dev = torch.device(dev)
        self.weights = json.loads((artifacts / "weights.json").read_text())
        self.gbm = {
            m: [lgb.Booster(model_file=str(p)) for p in sorted(artifacts.glob(f"gbm_{m}_f{k}.txt"))]
            for m in ("imu", "full")
        }
        self.nn = {m: [self._load(p) for p in sorted(artifacts.glob(f"nn_{m}_s*_f{k}.pt"))] for m in ("imu", "full")}
        for kind, models in (("gbm", self.gbm), ("nn", self.nn)):
            for mode, found in models.items():
                if not found:
                    raise FileNotFoundError(f"no {kind}_{mode} models in {artifacts}")

    def _load(self, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = GestureNet(state["mode"]).to(self.dev)
        model.load_state_dict(state["model"])
        return model.eval(), state["mean"], state["std"]

    def proba(self, sequence: pl.DataFrame, demographics: pl.DataFrame) -> tuple[np.ndarray, str]:
        """Class probabilities and the sensor mode that was used ("full" or "imu")."""
        left = demographics.height > 0 and demographics["handedness"][0] == 0
        seq = frame_to_sequence(sequence.sort("sequence_counter"), left_handed=bool(left))
        mode = "imu" if np.isnan(seq.tof).all() and np.isnan(seq.thm).all() else "full"

        feats = imu_features(seq) | optical_features(seq)
        arrays = dict(zip(("imu", "thm", "tof", "length"), pad(seq), strict=True))
        arrays = {k: np.asarray(v)[None] for k, v in arrays.items()}
        arrays["phase"] = np.zeros((1, C.MAX_LEN), np.float32)
        only = torch.zeros(1, dtype=torch.long, device=self.dev)
        total = np.zeros(len(C.GESTURES))
        for name, w in self.weights[mode].items():
            kind, m = name.split("_")
            if kind == "gbm":
                x = np.array([[feats[c] for c in self.gbm[m][0].feature_name()]], np.float32)
                p = np.mean([b.predict(x, num_threads=1)[0] for b in self.gbm[m]], axis=0)
            else:
                p = np.mean(
                    [predict(net, Data(arrays, mean, std, m, self.dev), only)[0] for net, mean, std in self.nn[m]],
                    axis=0,
                )
            total += w * p
        return total, mode

    def __call__(self, sequence: pl.DataFrame, demographics: pl.DataFrame) -> str:
        return C.GESTURES[int(decide(self.proba(sequence, demographics)[0][None])[0])]


def main() -> None:
    predictor = Predictor()
    test = pl.read_csv(C.RAW / "test.csv", infer_schema_length=None)
    demo = pl.read_csv(C.RAW / "test_demographics.csv")
    for (sid,), seq in test.partition_by("sequence_id", as_dict=True, maintain_order=True).items():
        who = demo.filter(pl.col("subject") == seq["subject"][0])
        p, mode = predictor.proba(seq, who)
        print(sid, f"{seq.height} samples, mode={mode}:", C.GESTURES[int(decide(p[None])[0])], f"(p={p.max():.2f})")


if __name__ == "__main__":
    main()
