PY ?= .venv/bin/python -I
SEEDS ?= 0 1

.PHONY: setup data baseline train ablation report test check
setup:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e ".[baseline,dev]"

data:  ## needs the competition CSV files in data/raw
	$(PY) -m cmi_bfrb.data

baseline:  ## re-score the original notebook under subject-safe validation
	$(PY) scripts/audit_baseline.py features
	$(PY) scripts/audit_baseline.py score

train:
	$(PY) -m cmi_bfrb.gbm --mode imu
	$(PY) -m cmi_bfrb.gbm --mode full
	for s in $(SEEDS); do for m in imu full; do $(PY) -m cmi_bfrb.nn --mode $$m --seed $$s || exit 1; done; done

ablation:  ## seed-0 networks without the upside-down augmentation; picked up by `make report`
	for m in imu full; do $(PY) -m cmi_bfrb.nn --mode $$m --seed 0 --flip-prob 0 --out artifacts/ablation_noflip || exit 1; done

report:
	$(PY) -m cmi_bfrb.ensemble
	$(PY) -m cmi_bfrb.plots

test:
	.venv/bin/python -m pytest -q
	.venv/bin/ruff check src scripts tests

check:
	$(PY) scripts/check_inference.py
