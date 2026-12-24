"""Per-sequence signal processing shared by training and inference.

Everything that depends on how the device sits on the arm is expressed in the sensor frame of a
*right-handed* wearer. Absolute heading (yaw) is discarded: it depends on where the participant's
chair happened to point, not on the gesture.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

G = 9.81

# IMU channels: four sensor-frame 3-vectors (these can be rotated together for augmentation) ...
VECTORS = ("acc", "lin", "grav", "gyro")
# ... followed by scalars that do not depend on the sensor frame.
SCALARS = ("lin_mag", "lin_up", "lin_side", "gyro_mag", "jerk_mag", "angle_from_end")
IMU_CHANNELS = tuple(f"{v}_{a}" for v in VECTORS for a in "xyz") + SCALARS


@dataclass
class Sequence:
    imu: np.ndarray  # (T, len(IMU_CHANNELS))
    thm: np.ndarray  # (T, 5), NaN where the sensor is dead
    tof: np.ndarray  # (T, 5, 8, 8) closeness in [0, 1], NaN where the sensor is dead


def _mirror_tof(tof: np.ndarray) -> np.ndarray:
    out = np.empty_like(tof)
    for dst, src in ((0, 0), (1, 1), (3, 3)):
        out[:, dst] = tof[:, src, :, ::-1]
    for dst, src in ((2, 4), (4, 2)):
        out[:, dst] = tof[:, src, ::-1, :]
    return out


def _interpolate(x: np.ndarray) -> np.ndarray:
    """Fill gaps inside each column; columns that are entirely missing stay NaN."""
    x = x.copy()
    t = np.arange(len(x))
    for col in x.reshape(len(x), -1).T:  # views into x
        bad = np.isnan(col)
        if bad.any() and not bad.all():
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
    return x


def _relative_rotvec(rot: Rotation, lag: int = 1) -> np.ndarray:
    n = len(rot)
    out = np.zeros((n, 3))
    if n > lag:
        out[lag:] = (rot[:-lag].inv() * rot[lag:]).as_rotvec()
    return out


def process(
    acc: np.ndarray,
    quat: np.ndarray,
    thm: np.ndarray,
    tof: np.ndarray,
    left_handed: bool = False,
    upside_down: bool = False,
) -> Sequence:
    """Turn raw columns of one sequence into model channels.

    ``quat`` is (w, x, y, z) as in the competition files, ``tof`` is (T, 320) with -1 for "no echo".
    """
    n = len(acc)
    acc = np.nan_to_num(_interpolate(np.asarray(acc, dtype=np.float64)))
    quat = _interpolate(np.asarray(quat, dtype=np.float64))
    thm = _interpolate(np.asarray(thm, dtype=np.float64))
    tof = np.asarray(tof, dtype=np.float64).reshape(n, 5, 8, 8)
    # No echo means nothing within range, i.e. the farthest possible reading.
    tof = np.where(np.isnan(tof), np.nan, np.where(tof < 0, 0.0, 1.0 - np.clip(tof, 0, 254) / 254.0))

    if np.isnan(quat).any() or (np.linalg.norm(quat, axis=1) < 1e-6).any():
        # Orientation unavailable: gravity is approximated by the slow part of the accelerometer.
        kernel = np.ones(min(15, n)) / min(15, n)
        weight = np.convolve(np.ones(n), kernel, "same")
        grav = np.stack([np.convolve(a, kernel, "same") / weight for a in acc.T], axis=1)
        gyro, up = np.zeros((n, 3)), grav / np.maximum(np.linalg.norm(grav, axis=1, keepdims=True), 1e-6)
        angle = np.zeros(n)
    else:
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
        up = rot.apply([0.0, 0.0, 1.0], inverse=True)
        grav = G * up
        gyro = _relative_rotvec(rot)
        angle = (rot[-1].inv() * rot).magnitude()
    lin = acc - grav

    if upside_down:  # worn rotated by 180 degrees around the sensor z axis
        for v in (acc, lin, grav, up, gyro):
            v[:, :2] *= -1
        thm = thm[:, [0, 3, 4, 1, 2]]
        tof = tof[:, [0, 3, 4, 1, 2], ::-1, ::-1]
    if left_handed:  # mirror along sensor x; angular velocity is a pseudo-vector
        for v in (acc, lin, grav, up):
            v[:, 0] *= -1
        gyro[:, 1:] *= -1
        thm = thm[:, [0, 1, 4, 3, 2]]
        tof = _mirror_tof(tof)

    lin_mag = np.linalg.norm(lin, axis=1)
    lin_up = (lin * up).sum(1)
    lin_side = np.sqrt(np.maximum(lin_mag**2 - lin_up**2, 0))
    jerk = np.linalg.norm(np.diff(lin, axis=0, prepend=lin[:1]), axis=1)
    scalars = np.stack([lin_mag, lin_up, lin_side, np.linalg.norm(gyro, axis=1), jerk, angle], axis=1)
    imu = np.concatenate([acc, lin, grav, gyro, scalars], axis=1)
    return Sequence(imu.astype(np.float32), thm.astype(np.float32), tof.astype(np.float32))
