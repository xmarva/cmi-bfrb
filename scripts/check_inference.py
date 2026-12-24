"""Check that single-sequence inference reproduces the out-of-fold predictions.

Training works on batches of preprocessed arrays, the evaluation API sends raw rows one sequence at a
time. If the two code paths disagreed, the local score would say nothing about a submission.

    python scripts/check_inference.py [sequences per fold]
"""

import sys

import numpy as np
import polars as pl

from cmi_bfrb import config as C
from cmi_bfrb.data import load_meta, load_train
from cmi_bfrb.ensemble import FAMILIES, load_family
from cmi_bfrb.infer import Predictor

per_fold = int(sys.argv[1]) if len(sys.argv) > 1 else 6
meta = load_meta().with_row_index("row")
demo = pl.read_csv(C.RAW / "train_demographics.csv")
test_columns = pl.read_csv(C.RAW / "test.csv", n_rows=1).columns
oof = {name: load_family(name)[0] for name in FAMILIES["full"]}
optical = [*C.THM, *C.TOF]
rng = np.random.default_rng(C.SEED)

worst = {"full": 0.0, "imu": 0.0}
checked = {"full": 0, "imu": 0}
for k in range(C.N_FOLDS):
    predictor = Predictor(fold=k)
    pool = meta.filter(pl.col("fold") == k)
    sample = pool[rng.choice(pool.height, per_fold, replace=False).tolist()]
    rows = load_train().filter(pl.col("sequence_id").is_in(sample["sequence_id"].to_list())).select(test_columns)
    for item in sample.iter_rows(named=True):
        seq = rows.filter(pl.col("sequence_id") == item["sequence_id"])
        who = demo.filter(pl.col("subject") == item["subject"])
        for frame in (seq, seq.with_columns(pl.lit(None, dtype=pl.Float32).alias(c) for c in optical)):
            got, mode = predictor.proba(frame, who)
            want = sum(w * oof[name][item["row"]] for name, w in predictor.weights[mode].items())
            worst[mode] = max(worst[mode], float(np.abs(got - want).max()))
            checked[mode] += 1
print("sequences checked:", checked, "| largest probability difference:", {m: f"{v:.1e}" for m, v in worst.items()})
if max(worst.values()) > 5e-3:
    sys.exit("inference does not reproduce the out-of-fold predictions")
