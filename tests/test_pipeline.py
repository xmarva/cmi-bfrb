import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from cmi_bfrb import config as C
from cmi_bfrb.data import TOF_NAN, pad
from cmi_bfrb.ensemble import crossfit_blend, decide, fit_weights
from cmi_bfrb.features import imu_features, optical_features
from cmi_bfrb.metric import score, score_modes
from cmi_bfrb.nn import N_OPT, Data, GestureNet, augment, optical_channels, predict, wear_upside_down
from cmi_bfrb.signals import IMU_CHANNELS, process


def recording(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rot = Rotation.from_rotvec(np.cumsum(rng.normal(0, 0.05, (n, 3)), axis=0))
    acc = rot.apply([0, 0, 9.81], inverse=True) + rng.normal(0, 0.5, (n, 3))
    quat = rot.as_quat()[:, [3, 0, 1, 2]]
    return acc, quat, rng.uniform(24, 34, (n, 5)), rng.integers(-1, 255, (n, 320)).astype(float)


def channel(seq, name):
    return seq.imu[:, IMU_CHANNELS.index(name)]


def test_metric_collapses_non_targets():
    y = np.arange(len(C.GESTURES))
    confused = y.copy()
    confused[C.N_BFRB :] = C.N_BFRB  # mixing up non-BFRB gestures with each other costs nothing
    assert score(y, confused)["score"] == pytest.approx(1.0)
    wrong_bfrb = np.where(y < C.N_BFRB, 0, y)  # right side of the binary split, wrong gesture
    s = score(y, wrong_bfrb)
    assert s["binary_f1"] == pytest.approx(1.0) and s["macro_f1"] < 0.3


def test_mixed_score_lies_between_modes():
    y = np.tile(np.arange(18), 10)
    m = score_modes(y, y, np.roll(y, 1))
    assert m["imu"]["score"] < m["mixed"]["score"] < m["full"]["score"]


def test_gravity_is_removed():
    seq = process(*recording())
    grav = np.stack([channel(seq, f"grav_{a}") for a in "xyz"], 1)
    np.testing.assert_allclose(np.linalg.norm(grav, axis=1), 9.81, rtol=1e-4)
    assert channel(seq, "lin_mag").mean() < 1.5 < channel(seq, "acc_z").std() + 9.81


def test_yaw_does_not_matter():
    acc, quat, thm, tof = recording()
    turned = (Rotation.from_euler("z", 77, degrees=True) * Rotation.from_quat(quat[:, [1, 2, 3, 0]])).as_quat()
    a, b = process(acc, quat, thm, tof), process(acc, turned[:, [3, 0, 1, 2]], thm, tof)
    np.testing.assert_allclose(a.imu, b.imu, atol=1e-4)


@pytest.mark.parametrize("kw", [{"left_handed": True}, {"upside_down": True}])
def test_wear_corrections_keep_magnitudes(kw):
    raw = recording()
    a, b = process(*raw), process(*raw, **kw)
    for name in ("lin_mag", "gyro_mag", "lin_up", "jerk_mag"):
        np.testing.assert_allclose(channel(a, name), channel(b, name), atol=1e-5)
    assert not np.allclose(channel(a, "lin_x"), channel(b, "lin_x"))
    np.testing.assert_allclose(np.sort(a.tof.reshape(60, -1)), np.sort(b.tof.reshape(60, -1)))


def test_mirroring_equals_recording_the_mirrored_motion():
    """gyro must transform as a pseudo-vector: mirror the physical motion and compare."""
    acc, quat, thm, tof = recording()
    m = np.diag([-1.0, 1.0, 1.0])
    rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    mirrored = Rotation.from_matrix(m @ rot @ m).as_quat()[:, [3, 0, 1, 2]]
    a = process(acc @ m, mirrored, thm, tof)
    b = process(acc, quat, thm, tof, left_handed=True)
    np.testing.assert_allclose(a.imu, b.imu, atol=1e-4)


@pytest.mark.parametrize("n", [1, 2, 7, 60, 400])
def test_any_length_and_missing_sensors(n):
    acc, quat, thm, tof = recording(n)
    dead = process(acc, np.full_like(quat, np.nan), np.full_like(thm, np.nan), np.full_like(tof, np.nan))
    assert np.isfinite(dead.imu).all() and np.isfinite(list(imu_features(dead).values())).all()
    assert optical_features(dead).keys() == optical_features(process(acc, quat, thm, tof)).keys()
    imu, _, packed, length = pad(dead)
    assert length == min(n, C.MAX_LEN) and (packed == TOF_NAN).all()
    np.testing.assert_array_equal(imu[-1], dead.imu[-1])


def batch_of(seq):
    imu, thm, tof, n = pad(seq)
    valid = torch.arange(C.MAX_LEN)[None] >= C.MAX_LEN - n
    opt = optical_channels(torch.from_numpy(thm)[None], torch.from_numpy(tof)[None], valid)
    return torch.from_numpy(imu).T[None], opt, valid


def test_flip_augmentation_matches_the_physical_correction():
    raw = recording()
    imu, opt, _ = batch_of(process(*raw))
    want_imu, want_opt, _ = batch_of(process(*raw, upside_down=True))
    got_imu, got_opt = wear_upside_down(imu, opt, torch.tensor([True]))
    torch.testing.assert_close(got_imu, want_imu, atol=1e-4, rtol=0)
    torch.testing.assert_close(got_opt, want_opt, atol=1e-4, rtol=0)


def test_padding_does_not_leak_into_the_network():
    torch.manual_seed(0)
    imu, opt, valid = batch_of(process(*recording(40)))
    assert opt.shape[1] == N_OPT and opt[..., ~valid[0]].abs().sum() == 0
    a_imu, a_opt, a_valid, _ = augment(imu, opt, valid, valid.float(), flip_prob=0.5)
    assert a_valid[0, -1] and a_imu[..., ~a_valid[0]].abs().sum() == 0 and a_opt[..., ~a_valid[0]].abs().sum() == 0
    logits, _, _, mask = GestureNet("full").eval()(imu, opt, valid)
    assert logits.shape == (1, 18) and mask.sum() == 10


def test_blend_weights_find_the_better_model_and_never_see_their_own_fold():
    rng = np.random.default_rng(0)
    y, fold = rng.integers(0, 18, 900), np.repeat(np.arange(3), 300)
    good = np.full((900, 18), 0.02)
    good[np.arange(900), y] = 0.66
    noise = rng.dirichlet(np.ones(18), 900)
    probs = np.stack([good, noise])
    assert fit_weights(probs, y)[0] > 0.9
    before = crossfit_blend(probs, y, fold)
    shuffled = np.where(fold == 0, rng.permutation(y), y)  # labels of fold 0 must not affect its own blend
    np.testing.assert_allclose(crossfit_blend(probs, shuffled, fold)[fold == 0], before[fold == 0])


def test_decision_uses_group_mass_first():
    p = np.zeros((1, 18))
    p[0, :3] = 0.2  # 0.6 spread over three BFRBs beats a single 0.4 on a non-BFRB gesture
    p[0, 10] = 0.4
    p[0, 1] += 0.01
    assert decide(p)[0] == 1


@pytest.mark.parametrize("mode", ["imu", "full"])
def test_cpu_prediction(mode):
    imu, thm, tof, n = pad(process(*recording()))
    arrays = {"imu": imu, "thm": thm, "tof": tof, "length": np.int64(n), "phase": np.zeros(C.MAX_LEN, np.float32)}
    data = Data({k: np.asarray(v)[None] for k, v in arrays.items()}, 0.0, 1.0, mode, torch.device("cpu"))
    p = predict(GestureNet(mode), data, torch.zeros(1, dtype=torch.long))
    assert p.shape == (1, 18) and p.sum() == pytest.approx(1.0, abs=1e-5)
