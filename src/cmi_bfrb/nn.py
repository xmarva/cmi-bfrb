"""Sequence models: SE-ResCNN encoders, a BiLSTM and attention pooling, with auxiliary heads.

python -m cmi_bfrb.nn --mode imu --seed 0
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import config as C
from .data import TOF_NAN, load_arrays, load_meta
from .metric import score
from .signals import IMU_CHANNELS, VECTORS

# oneDNN cannot build its no-grad LSTM on Apple CPUs ("could not create a primitive"); nothing here needs oneDNN.
torch.backends.mkldnn.enabled = False

N_VEC = 3 * len(VECTORS)
N_OPT = 5 * (16 + 3) + 10


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# --------------------------------------------------------------------------- inputs


def optical_channels(thm: torch.Tensor, tof: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B,T,5) temperatures and (B,T,5,8,8) uint8 closeness -> (B, N_OPT, T), dead sensors as zeros."""
    b, t = thm.shape[:2]
    alive = (tof[..., 0, 0] != TOF_NAN)[..., None]
    x = tof.float() / 254.0
    pooled = x.reshape(b, t, 5, 4, 2, 4, 2).mean((4, 6)).flatten(3)
    flat = x.flatten(3)
    stats = torch.stack([flat.mean(-1), flat.amax(-1), (flat > 0).float().mean(-1)], -1)
    tof_ch = (torch.cat([pooled, stats], -1) * alive).flatten(2)

    ok = ~torch.isnan(thm) & valid[..., None]
    raw = torch.where(ok, thm, 0.0)
    mean = raw.sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1)
    absolute = torch.where(ok, (thm - 27.0) / 3.0, 0.0)
    relative = torch.where(ok, thm - mean, 0.0)
    return torch.cat([tof_ch, absolute, relative], -1).transpose(1, 2)


def random_rotation(b: int, sigma: float, dev) -> torch.Tensor:
    """Small random rotations (Rodrigues) that imitate a strap sitting slightly differently."""
    v = torch.randn(b, 3, device=dev) * sigma
    theta = v.norm(dim=1).clamp(min=1e-6)
    k = v / theta[:, None]
    zero = torch.zeros(b, device=dev)
    K = torch.stack([zero, -k[:, 2], k[:, 1], k[:, 2], zero, -k[:, 0], -k[:, 1], k[:, 0], zero], 1)
    K = K.reshape(b, 3, 3)
    s, c = theta.sin()[:, None, None], theta.cos()[:, None, None]
    return torch.eye(3, device=dev) + s * K + (1 - c) * (K @ K)


def _flip_index() -> list[int]:
    """Where each optical channel comes from when the device is worn rotated by 180 degrees."""
    sensors = (0, 3, 4, 1, 2)
    tof = [19 * s + (15 - px if px < 16 else px) for s in sensors for px in range(19)]
    return tof + [95 + s for s in sensors] + [100 + s for s in sensors]


FLIP_OPT = _flip_index()


def wear_upside_down(imu, opt, rows):
    """Rotate the device by 180 degrees around the sensor z axis for the selected batch rows."""
    sign = torch.ones(imu.shape[1], device=imu.device)
    sign[[3 * g + a for g in range(len(VECTORS)) for a in (0, 1)]] = -1
    pick = rows[:, None, None]
    imu = torch.where(pick, imu * sign[None, :, None], imu)
    return imu, None if opt is None else torch.where(pick, opt[:, FLIP_OPT], opt)


def augment(imu, opt, valid, phase, rot_sigma: float = 0.2, flip_prob: float = 0.0):
    """Batch augmentation on (B, C, T) tensors that are right-aligned in time."""
    b, _, t = imu.shape
    dev = imu.device
    if flip_prob > 0:
        imu, opt = wear_upside_down(imu, opt, torch.rand(b, device=dev) < flip_prob)
    R = random_rotation(b, rot_sigma, dev)
    vec = torch.einsum("bij,bgjt->bgit", R, imu[:, :N_VEC].reshape(b, -1, 3, t)).reshape(b, N_VEC, t)
    imu = torch.cat([vec, imu[:, N_VEC:]], 1)

    # Time stretch around the right edge, done as one gather with linear interpolation.
    speed = torch.empty(b, 1, device=dev).uniform_(0.8, 1.25)
    src = (t - 1) - (t - 1 - torch.arange(t, device=dev).float())[None] * speed
    inside = src >= 0
    lo = src.clamp(0, t - 1).floor().long()
    hi, w = (lo + 1).clamp(max=t - 1), (src.clamp(0, t - 1) - lo)

    def warp(x):
        a = x.gather(2, lo[:, None].expand(-1, x.shape[1], -1))
        z = x.gather(2, hi[:, None].expand(-1, x.shape[1], -1))
        return (a + (z - a) * w[:, None]) * inside[:, None]

    imu, opt = warp(imu), None if opt is None else warp(opt)
    valid = valid.gather(1, lo) & inside
    phase = phase.gather(1, lo) * inside

    # Drop a random part of the approach movement so the model cannot rely on it.
    length = valid.sum(1, keepdim=True)
    cut = (torch.rand(b, 1, device=dev) * 0.3 * length * (torch.rand(b, 1, device=dev) < 0.5)).long()
    valid = valid & (torch.arange(t, device=dev)[None] >= t - length + cut)
    imu = (imu + torch.randn_like(imu) * 0.03) * valid[:, None]
    if opt is not None:
        keep = (torch.rand(b, 5, device=dev) > 0.1).float()
        gate = torch.cat([keep.repeat_interleave(19, 1), keep, keep], 1)
        opt = opt * gate[..., None] * valid[:, None]
    return imu, opt, valid, phase


# --------------------------------------------------------------------------- model


class SEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, drop: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(c_out), nn.SiLU(),
            nn.Conv1d(c_out, c_out, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(c_out),
        )  # fmt: skip
        self.se = nn.Sequential(nn.Linear(c_out, c_out // 8), nn.SiLU(), nn.Linear(c_out // 8, c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.body(x)
        h = h * torch.sigmoid(self.se(h.mean(2)))[..., None]
        return self.drop(F.max_pool1d(F.silu(h + self.skip(x)), 2))


def encoder(c_in: int, widths: tuple[int, int], drop: float) -> nn.Module:
    return nn.Sequential(
        nn.BatchNorm1d(c_in), SEBlock(c_in, widths[0], 5, drop), SEBlock(widths[0], widths[1], 3, drop)
    )


class GestureNet(nn.Module):
    """Output stride is 4: 128 samples become 32 time steps.

    LSTM rather than GRU: on Apple's MPS backend it is ten times faster at the same width.
    """

    def __init__(self, mode: str, hidden: int = 128, drop: float = 0.25):
        super().__init__()
        self.mode = mode
        self.imu = encoder(len(IMU_CHANNELS), (64, 128), drop)
        self.opt = encoder(N_OPT, (96, 128), drop + 0.1) if mode == "full" else None
        width = 256 if mode == "full" else 128
        self.rnn = nn.LSTM(width, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.phase = nn.Linear(2 * hidden, 1)
        dim = 4 * hidden
        self.neck = nn.Sequential(nn.BatchNorm1d(dim), nn.Dropout(0.4), nn.Linear(dim, 192), nn.SiLU())
        self.gesture = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, len(C.GESTURES)))
        self.orientation = nn.Linear(192, len(C.ORIENTATIONS))

    def forward(self, imu, opt, valid):
        h = self.imu(imu)
        if self.opt is not None:
            h = torch.cat([h, self.opt(opt)], 1)
        h, _ = self.rnn(h.transpose(1, 2))
        mask = valid[:, 3::4]  # right-aligned, so the last sample of each stride-4 window decides
        att = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        pooled = torch.cat([(h * att[..., None]).sum(1), h.masked_fill(~mask[..., None], -1e4).amax(1)], 1)
        z = self.neck(pooled)
        return self.gesture(z), self.orientation(z), self.phase(h).squeeze(-1), mask


# --------------------------------------------------------------------------- training


def soft_ce(logits, target):
    return -(target * F.log_softmax(logits, 1)).sum(1).mean()


class Data:
    """Whole dataset kept on the accelerator; batches are plain index selects."""

    def __init__(self, arrays: dict[str, np.ndarray], mean, std, mode: str, dev):
        self.valid = torch.arange(C.MAX_LEN)[None] >= C.MAX_LEN - torch.from_numpy(arrays["length"])[:, None]
        imu = (torch.from_numpy(arrays["imu"]) - mean) / std
        self.imu = (imu * self.valid[..., None]).transpose(1, 2).to(dev)
        self.valid = self.valid.to(dev)
        self.phase = torch.from_numpy(arrays["phase"]).to(dev)
        self.opt = None
        if mode == "full":
            thm, tof = torch.from_numpy(arrays["thm"]), torch.from_numpy(arrays["tof"])
            parts = [optical_channels(thm[i : i + 256].to(dev), tof[i : i + 256].to(dev), self.valid[i : i + 256])
                     for i in range(0, len(thm), 256)]  # fmt: skip
            self.opt = torch.cat(parts)

    def batch(self, i):
        return self.imu[i], None if self.opt is None else self.opt[i], self.valid[i], self.phase[i]


def imu_scale(imu: np.ndarray, length: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel scale. Sensor-frame vectors share one scale and stay uncentred, so rotations are valid."""
    valid = np.arange(C.MAX_LEN)[None] >= C.MAX_LEN - length[:, None]
    x = imu[valid]
    mean, std = x.mean(0), x.std(0)
    for g in range(len(VECTORS)):
        sl = slice(3 * g, 3 * g + 3)
        mean[sl], std[sl] = 0.0, np.sqrt((x[:, sl] ** 2).mean())
    return torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(np.maximum(std, 1e-3).astype(np.float32))


@torch.no_grad()
def predict(model: nn.Module, data: Data, idx: torch.Tensor) -> np.ndarray:
    model.eval()
    out = [model(*data.batch(i)[:3])[0].softmax(1).float().cpu() for i in idx.split(256)]
    return torch.cat(out).numpy()


def train_fold(mode, seed, k, arrays, meta, epochs, dev, batch=128, lr=3e-3, log_every=0, flip_prob=0.0):
    torch.manual_seed(1000 * seed + k)
    recorded, corrected = arrays
    y, fold = meta["y"].to_numpy(), meta["fold"].to_numpy()
    tr = np.flatnonzero(fold != k)
    va = torch.from_numpy(np.flatnonzero(fold == k)).to(dev)
    mean, std = imu_scale(corrected["imu"][tr], corrected["length"][tr])
    train = Data({a: v[tr] for a, v in corrected.items()}, mean, std, mode, dev)
    full = Data(recorded, mean, std, mode, dev)
    y_tr = torch.from_numpy(y[tr]).to(dev)
    o_tr = torch.from_numpy(meta["orientation_id"].to_numpy()[tr]).to(dev)
    eye_y = torch.eye(len(C.GESTURES), device=dev) * 0.95 + 0.05 / len(C.GESTURES)
    eye_o = torch.eye(len(C.ORIENTATIONS), device=dev)

    model = GestureNet(mode).to(dev)
    ema = GestureNet(mode).to(dev)
    ema.load_state_dict(model.state_dict())
    ema_floats, model_floats = ([v for v in m.state_dict().values() if v.dtype.is_floating_point] for m in (ema, model))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / 150, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))) + 1e-3)
    )
    step = 0
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(tr), device=dev)[: len(tr) // batch * batch].split(batch):
            imu, optical, valid, phase = augment(*train.batch(i), flip_prob=flip_prob)
            ty, to = eye_y[y_tr[i]], eye_o[o_tr[i]]
            if torch.rand(()) < 0.5 and epoch < epochs - 5:  # mixup, switched off for the last epochs
                lam = float(np.random.default_rng(step + 10_000 * seed).beta(0.4, 0.4))
                j = torch.randperm(batch, device=dev)
                imu = lam * imu + (1 - lam) * imu[j]
                optical = None if optical is None else lam * optical + (1 - lam) * optical[j]
                valid, phase = valid | valid[j], lam * phase + (1 - lam) * phase[j]
                ty, to = lam * ty + (1 - lam) * ty[j], lam * to + (1 - lam) * to[j]
            g, o, p, mask = model(imu, optical, valid)
            bce = F.binary_cross_entropy_with_logits(p, phase[:, 3::4].clamp(0, 1), reduction="none")
            loss = soft_ce(g, ty) + 0.3 * soft_ce(o, to) + 0.3 * (bce * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(0.998, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(ema_floats, model_floats, 1 - decay)
        if log_every and (epoch + 1) % log_every == 0:
            s = score(y[va.cpu().numpy()], predict(ema, full, va).argmax(1))
            print(f"  epoch {epoch + 1} loss {loss.item():.3f} val {s['score']:.4f}", flush=True)
    state = {"model": {n: v.cpu() for n, v in ema.state_dict().items()}, "mean": mean, "std": std, "mode": mode}
    return predict(ema, full, va), va.cpu().numpy(), state


def run(mode: str, seed: int, epochs: int, folds: list[int], log_every: int, flip_prob: float, out: Path) -> None:
    dev = device()
    keys = ("imu", "length", "phase") + (("thm", "tof") if mode == "full" else ())
    arrays, meta = load_arrays(*keys), load_meta()
    y = meta["y"].to_numpy()
    oof = np.zeros((len(y), len(C.GESTURES)), np.float32)
    out.mkdir(parents=True, exist_ok=True)
    for k in folds:
        t0 = time.time()
        pred, va, state = train_fold(mode, seed, k, arrays, meta, epochs, dev, log_every=log_every, flip_prob=flip_prob)
        oof[va] = pred
        torch.save(state, out / f"nn_{mode}_s{seed}_f{k}.pt")
        print(f"nn/{mode} seed {seed} fold {k}",
              {m: round(v, 4) for m, v in score(y[va], pred.argmax(1)).items()},
              f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
    if len(folds) == C.N_FOLDS:
        np.savez(out / f"oof_nn_{mode}_s{seed}.npz", oof=oof)
        print(f"nn/{mode} seed {seed} OOF", score(y, oof.argmax(1)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("imu", "full"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--flip-prob", type=float, default=0.1, help="share of samples shown as if worn upside down")
    p.add_argument("--out", type=Path, default=C.ARTIFACTS)
    a = p.parse_args()
    run(a.mode, a.seed, a.epochs, a.folds, a.log_every, a.flip_prob, a.out)
