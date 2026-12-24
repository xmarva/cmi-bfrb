"""Hand-crafted features of one processed sequence for gradient boosting."""

import warnings

import numpy as np

from .signals import IMU_CHANNELS, Sequence

STATS = ("mean", "std", "min", "max", "q10", "q25", "q50", "q75", "q90", "mad1", "skew")
SPECTRAL = ("lin_x", "lin_y", "lin_z", "lin_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag", "grav_x", "grav_y")
N_BINS = 6
FREQ_EDGES = np.array([0.0, 0.03, 0.08, 0.14, 0.2, 0.28, 0.38, 0.51])  # cycles per sample
PAIRS = (("lin_x", "lin_y"), ("lin_x", "lin_z"), ("lin_y", "lin_z"), ("gyro_x", "gyro_y"),
         ("gyro_x", "gyro_z"), ("gyro_y", "gyro_z"), ("lin_mag", "gyro_mag"))  # fmt: skip


def _stats(x: np.ndarray) -> np.ndarray:
    """(T, C) -> (C, len(STATS))"""
    mean, std = x.mean(0), x.std(0)
    skew = ((x - mean) ** 3).mean(0) / np.maximum(std, 1e-6) ** 3
    mad1 = np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else np.zeros(x.shape[1])
    quantiles = np.quantile(x, [0, 1, 0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    return np.stack([mean, std, *quantiles, mad1, skew], axis=1)


def _spectrum(x: np.ndarray) -> np.ndarray:
    """(T, C) -> (C, n_bands + 3): band power shares, dominant frequency, entropy, log power."""
    n = len(x)
    x = (x - x.mean(0)) * np.hanning(n)[:, None]
    power = np.abs(np.fft.rfft(x, n=128, axis=0)) ** 2
    freq = np.fft.rfftfreq(128)
    total = power.sum(0) + 1e-9
    share = power / total
    band = np.digitize(freq, FREQ_EDGES) - 1
    bands = np.stack([share[band == b].sum(0) for b in range(len(FREQ_EDGES) - 1)], axis=1)
    entropy = -(share * np.log(share + 1e-12)).sum(0)
    return np.column_stack([bands, freq[power.argmax(0)], entropy, np.log(total / n)])


def _bins(x: np.ndarray) -> np.ndarray:
    if len(x) < N_BINS:  # too short to split: repeat samples instead of averaging empty bins
        x = x[np.arange(N_BINS) * len(x) // N_BINS]
    return np.stack([part.mean(0) for part in np.array_split(x, N_BINS)], axis=1)


def imu_features(s: Sequence) -> dict[str, float]:
    x = s.imu.astype(np.float64)
    tail = x[len(x) // 2 :]  # the gesture always ends the recording
    out: dict[str, float] = {"n": len(x)}
    for part, data in (("all", x), ("tail", tail)):
        for name, row in zip(IMU_CHANNELS, _stats(data), strict=True):
            out |= {f"{name}__{part}_{k}": v for k, v in zip(STATS, row, strict=True)}
    for name, row in zip(IMU_CHANNELS, _bins(x), strict=True):
        out |= {f"{name}__bin{i}": v for i, v in enumerate(row)}
    idx = [IMU_CHANNELS.index(c) for c in SPECTRAL]
    n_bands = len(FREQ_EDGES) - 1
    for name, row in zip(SPECTRAL, _spectrum(tail[:, idx]), strict=True):
        out |= {f"{name}__band{i}": row[i] for i in range(n_bands)}
        out |= {f"{name}__domfreq": row[-3], f"{name}__specent": row[-2], f"{name}__logpow": row[-1]}
    for a, b in PAIRS:
        va, vb = tail[:, IMU_CHANNELS.index(a)], tail[:, IMU_CHANNELS.index(b)]
        sd = va.std() * vb.std()
        out[f"corr__{a}__{b}"] = ((va - va.mean()) * (vb - vb.mean())).mean() / sd if sd > 1e-9 else 0.0
    return out


def optical_features(s: Sequence) -> dict[str, float]:
    """Thermopile and time-of-flight features; dead sensors yield NaN, which LightGBM handles."""
    n = len(s.thm)
    out: dict[str, float] = {}
    thm = s.thm.astype(np.float64)
    head, tail = thm[: max(n // 6, 1)], thm[n // 2 :]
    ambient = head.mean(0)
    st = _stats(tail)
    for i in range(5):
        out |= {f"thm{i + 1}__tail_{k}": v for k, v in zip(STATS, st[i], strict=True)}
        out[f"thm{i + 1}__rise"] = tail[:, i].mean() - ambient[i]
        out |= {f"thm{i + 1}__bin{b}": v for b, v in enumerate(_bins(thm - ambient)[i])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all sensors dead
        centred = tail.mean(0) - np.nanmean(tail.mean(0))
    out |= {f"thm{i + 1}__rel": centred[i] for i in range(5)}

    tof = s.tof.astype(np.float64)
    flat = tof.reshape(n, 5, 64)
    series = {"mean": flat.mean(2), "max": flat.max(2), "std": flat.std(2),
              "echo": np.where(np.isnan(flat[..., 0]), np.nan, (flat > 0).mean(2))}  # fmt: skip
    for key, x in series.items():
        st, bins = _stats(x[n // 2 :]), _bins(x)
        for i in range(5):
            out |= {f"tof{i + 1}_{key}__tail_{k}": v for k, v in zip(STATS, st[i], strict=True)}
            out |= {f"tof{i + 1}_{key}__bin{b}": v for b, v in enumerate(bins[i])}
    pooled = tof[n // 2 :].reshape(-1, 5, 4, 2, 4, 2).mean((0, 3, 5))
    out |= {f"tof{i + 1}__px{r}{c}": pooled[i, r, c] for i in range(5) for r in range(4) for c in range(4)}
    return out


def is_optical(name: str) -> bool:
    return name.startswith(("thm", "tof"))
