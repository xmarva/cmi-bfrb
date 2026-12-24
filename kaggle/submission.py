"""Kaggle notebook/script for a (late) submission.

Attach two inputs: the competition itself and a dataset made by `scripts/make_kaggle_dataset.sh`,
which contains the `cmi_bfrb` package and the trained `artifacts/`. Internet can stay off.
"""

import os
import sys
from pathlib import Path

INPUT = Path("/kaggle/input")
COMPETITION = "cmi-detect-behavior-with-sensor-data"
bundle = next(INPUT.rglob("cmi_bfrb/config.py")).parents[1]
competition = next(p.parent for p in INPUT.rglob("test_demographics.csv"))
sys.path[:0] = [str(bundle), str(competition)]

import kaggle_evaluation.cmi_inference_server  # noqa: E402

from cmi_bfrb.infer import Predictor  # noqa: E402

predictor = Predictor(bundle / "artifacts")


def predict(sequence, demographics) -> str:
    return predictor(sequence, demographics)


server = kaggle_evaluation.cmi_inference_server.CMIInferenceServer(predict)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.serve()
else:
    server.run_local_gateway(
        data_paths=(str(competition / "test.csv"), str(competition / "test_demographics.csv"))
    )
