"""Figures for the README.

python -m cmi_bfrb.plots            # all figures
python -m cmi_bfrb.plots signals    # selected ones
"""

import json
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score

from . import config as C
from .data import frame_to_sequence, load_meta, load_train
from .ensemble import decide
from .signals import IMU_CHANNELS, _mirror_tof

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#b9b9b9"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)
# Keeps value labels readable where a gridline runs behind them.
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
SHORT = [*C.BFRB, "Any non-BFRB gesture"]

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 1.8,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 170,
        "savefig.facecolor": "white",
    }
)


def _save(fig, name: str, title: str, subtitle: str, top: float) -> None:
    """Title block in inches, so it looks the same on figures of any height."""
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top / h)
    x = 0.02
    fig.text(x, 1 - 0.16 / h, title, fontsize=13.5, fontweight="bold", va="top")
    fig.text(x, 1 - 0.45 / h, subtitle, fontsize=10, color=MUTED, va="top", linespacing=1.4)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png")
    plt.close(fig)
    print("wrote", C.FIGURES / f"{name}.png")


def _handedness() -> dict[str, bool]:
    d = pl.read_csv(C.RAW / "train_demographics.csv")
    return dict(zip(d["subject"], d["handedness"] == 0, strict=True))


# --------------------------------------------------------------------------- data figures


def signals() -> None:
    """One BFRB and one non-BFRB recording of the same participant and posture."""
    df = load_train()
    left = _handedness()
    meta = load_meta().filter(pl.col("orientation") == "Seated Straight")
    pair = ("Eyebrow - pull hair", "Text on phone")
    lengths = df.group_by("sequence_id").agg(pl.len().alias("n"), pl.col("tof_1_v0").is_not_null().all().alias("ok"))
    meta = (
        meta.join(lengths, on="sequence_id").filter(pl.col("ok") & pl.col("n").is_between(55, 75)).sort("sequence_id")
    )
    both = [set(meta.filter(pl.col("gesture") == g)["subject"]) for g in pair]
    who = sorted(both[0] & both[1])[0]

    fig, axes = plt.subplots(3, 2, figsize=(10, 6.6), sharex="col", sharey="row", height_ratios=[1, 1, 1.05])
    fig.subplots_adjust(left=0.085, right=0.9, bottom=0.08, hspace=0.32, wspace=0.07)
    for j, g in enumerate(pair):
        sid = meta.filter((pl.col("gesture") == g) & (pl.col("subject") == who))["sequence_id"][0]
        raw = df.filter(pl.col("sequence_id") == sid)
        s = frame_to_sequence(raw, left[who])
        t = np.arange(len(s.imu))
        start = int(np.argmax((raw["behavior"] == C.GESTURE_PHASE).to_numpy()))
        ch = {c: s.imu[:, i] for i, c in enumerate(IMU_CHANNELS)}
        axes[0, j].plot(t, ch["lin_mag"], color=BLUE)
        for a, color in zip("xyz", (BLUE, ORANGE, AQUA), strict=True):
            axes[1, j].plot(t, ch[f"grav_{a}"], color=color, label=a)
        im = axes[2, j].imshow(
            s.tof.mean((2, 3)).T,
            aspect="auto",
            cmap=SEQUENTIAL,
            vmin=0,
            vmax=0.8,
            extent=(-0.5, len(t) - 0.5, 5.5, 0.5),
        )
        for ax in axes[:, j]:
            ax.axvline(start, color=MUTED, lw=1.2, ls=(0, (5, 3)))
            ax.margins(x=0)
        for ax in axes[:2, j]:
            ax.grid(axis="y")
        axes[0, j].text(start + 0.8, 0.95, "gesture starts", color=MUTED, fontsize=9, va="top",
                        transform=axes[0, j].get_xaxis_transform())  # fmt: skip
        axes[0, j].set_title(f"{g}  ({'BFRB' if g in C.BFRB else 'non-BFRB'})")
        axes[2, j].set_xlabel("sample")
        axes[2, j].set_yticks(range(1, 6))
    axes[0, 0].set_ylabel("linear accel., m/s²")
    axes[1, 0].set_ylabel("gravity in sensor\nframe, m/s²")
    axes[2, 0].set_ylabel("ToF sensor")
    axes[1, 1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.2, title="axis", title_fontsize=9)
    box = axes[2, 1].get_position()
    cax = fig.add_axes((0.915, box.y0, 0.012, box.height))
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("closeness (1 = touching)", fontsize=9)
    _save(
        fig, "signals", "What the wristband sees",
        "Same participant and posture. Gravity gives the wrist pose, time-of-flight shows how close the face is.",
        top=1.15,
    )  # fmt: skip


def wear() -> None:
    """Two participants wore the device upside down; left-handers see a mirrored ToF pattern."""
    df = load_train().filter((pl.col("behavior") == C.GESTURE_PHASE) & (pl.col("sequence_type") == "Target"))
    left = _handedness()
    rows, maps = [], {True: [], False: []}
    for (subject,), g in df.partition_by("subject", as_dict=True).items():
        pose = g.filter(pl.col("rot_w").is_not_null())
        rows.append((subject, frame_to_sequence(pose, False).imu[:, IMU_CHANNELS.index("grav_y")].mean()))
        seen = g.filter(pl.all_horizontal(pl.col([f"tof_{i}_v0" for i in range(1, 6)]).is_not_null()))
        if subject not in C.UPSIDE_DOWN and seen.height > 500:
            maps[left[subject]].append((frame_to_sequence(seen, False).tof > 0).mean(0))
    fig = plt.figure(figsize=(10, 4.3))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], left=0.065, right=0.985, bottom=0.12, wspace=0.16)
    ax = fig.add_subplot(grid[0])
    rows.sort(key=lambda r: r[1])
    gy = np.array([r[1] for r in rows])
    odd = np.array([r[0] in C.UPSIDE_DOWN for r in rows])
    rank = np.arange(len(gy))
    ax.scatter(rank[~odd], gy[~odd], s=26, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.scatter(rank[odd], gy[odd], s=46, color=ORANGE, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=GRID, lw=1)
    ax.text(5, gy[odd].mean(), "\n".join(C.UPSIDE_DOWN), va="center", fontsize=9)
    ax.set_ylim(gy.min() - 1.2, gy.max() + 0.8)
    ax.set(
        xlabel=f"{len(gy)} participants, sorted",
        xticks=[],
        ylabel="m/s²",
        title="Mean gravity along sensor y, BFRB gestures",
    )
    ax.grid(axis="y")

    sub = grid[1].subgridspec(3, 6, width_ratios=[0.62, 1, 1, 1, 1, 1], hspace=0.12, wspace=0.12)
    right_map, left_map = np.mean(maps[False], 0), np.mean(maps[True], 0)
    for r, (label, m) in enumerate(
        (
            ("Right-\nhanded", right_map),
            ("Left-\nhanded", left_map),
            ("Left,\nmirrored", _mirror_tof(left_map[None])[0]),
        )
    ):
        tag = fig.add_subplot(sub[r, 0])
        tag.axis("off")
        tag.text(0, 0.5, label, va="center", fontsize=9.5)
        for i in range(5):
            a = fig.add_subplot(sub[r, i + 1])
            a.imshow(m[i], cmap=SEQUENTIAL, vmin=0, vmax=1)
            a.set(xticks=[], yticks=[])
            a.spines[:].set_visible(False)
            if r == 0:
                a.set_title(f"ToF {i + 1}", fontweight="normal", fontsize=9.5, loc="center")
    _save(
        fig, "wear", "How the device is worn changes the signal",
        "Left: two people wore it rotated by 180°. Right: share of frames with an echo in a pixel (white 0, dark 1);\n"
        "swapping sensors 3 and 5 and flipping the grids makes left-handers look like right-handers.",
        top=1.35,
    )  # fmt: skip


# --------------------------------------------------------------------------- result figures


def _results() -> dict:
    return json.loads((C.METRICS / "results.json").read_text())


def _oof() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    d = np.load(C.ARTIFACTS / "oof_ensemble.npz")
    return load_meta()["y"].to_numpy(), {m: decide(d[m]) for m in ("full", "imu")}


def validation_gap() -> None:
    audit = json.loads((C.METRICS / "baseline_audit.json").read_text())
    lb = json.loads((C.METRICS / "leaderboard.json").read_text())["committed_baseline"]
    rows = [
        ("Random folds, all sensors (the notebook's protocol)", audit["random/full"]["score"], NEUTRAL),
        ("Folds split by participant, all sensors", audit["by_subject/full"]["score"], NEUTRAL),
        ("Folds split by participant, half of the rows IMU-only", audit["by_subject/mixed"]["score"], BLUE),
        ("Kaggle public leaderboard", lb["public"], ORANGE),
        ("Kaggle private leaderboard", lb["private"], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    fig.subplots_adjust(left=0.43, right=0.95, bottom=0.05)
    pos = np.array([0, 1, 2, 3.35, 4.35])
    ax.barh(pos, [r[1] for r in rows], height=0.56, color=[r[2] for r in rows])
    for p, (_, v, _) in zip(pos, rows, strict=True):
        ax.text(v + 0.008, p, f"{v:.3f}", va="center", fontweight="bold")
    ax.set_yticks(pos, [r[0] for r in rows], color=INK)
    ax.set(xlim=(0, 0.88), xticks=[])
    ax.spines[["bottom"]].set_visible(False)
    ax.invert_yaxis()
    _save(
        fig, "validation_gap", "Same XGBoost baseline, three ways to validate it",
        "Competition metric. Only the third protocol mimics the hidden test set.",
        top=0.85,
    )  # fmt: skip


def models() -> None:
    audit = json.loads((C.METRICS / "baseline_audit.json").read_text())
    r = _results()
    rows = [
        ("Original XGBoost baseline", {m: audit[f"by_subject/{m}"] for m in ("full", "imu", "mixed")}),
        ("LightGBM, new features", r["single"]["gbm"]),
        ("CNN-LSTM", r["single"]["nn"]),
        ("Ensemble", r["ensemble"]),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.14)
    for i, (_, s) in enumerate(rows):
        ax.plot([s["imu"]["score"], s["full"]["score"]], [i, i], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        for mode, color in (("imu", ORANGE), ("full", BLUE)):
            v = s[mode]["score"]
            ax.scatter(v, i, s=95, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                       label={"imu": "IMU only", "full": "All sensors"}[mode] if i == 0 else None)  # fmt: skip
            side = -1 if mode == "imu" else 1
            ax.text(
                v + side * 0.011,
                i,
                f"{v:.3f}",
                ha="right" if side < 0 else "left",
                va="center",
                color=MUTED,
                bbox=LABEL_BOX,
            )
        v = s["mixed"]["score"]
        ax.scatter(v, i, s=95, color=INK, marker="D", edgecolor="white", linewidth=1.5, zorder=4,
                   label="50/50 mixture (≈ hidden test)" if i == 0 else None)  # fmt: skip
        ax.text(v, i - 0.24, f"{v:.3f}", ha="center", va="bottom", fontweight="bold")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], color=INK)
    ax.set_ylim(len(rows) - 0.55, -0.7)
    lo = min(s["imu"]["score"] for _, s in rows)
    ax.set_xlim(np.floor(lo * 20) / 20 - 0.05, 0.95)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("competition metric, out-of-fold, folds split by participant")
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.4)
    _save(
        fig, "models", "Every step helps, and IMU-only recordings are the hard half",
        "Out-of-fold score of each model with and without the optical sensors.",
        top=1.15,
    )  # fmt: skip


def confusion() -> None:
    y, pred = _oof()
    y9 = np.minimum(y, C.N_BFRB)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.24, wspace=0.04)
    for ax, (mode, title) in zip(axes, (("full", "All sensors"), ("imu", "IMU only")), strict=True):
        cm = confusion_matrix(y9, np.minimum(pred[mode], C.N_BFRB), normalize="true")
        ax.imshow(cm, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(9):
            for j in range(9):
                if cm[i, j] >= 0.03:
                    style = {"color": "white" if cm[i, j] > 0.5 else INK, "fontweight": "bold" if i == j else "normal"}
                    ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=9, **style)
        ax.set_xticks(np.arange(-0.5, 9), minor=True)
        ax.set_yticks(np.arange(-0.5, 9), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(9), SHORT, rotation=40, ha="right", rotation_mode="anchor", color=INK, fontsize=9)
        ax.set_yticks(range(9), SHORT, color=INK, fontsize=9)
        ax.set_title(title)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true gesture")
    _save(
        fig, "confusion", "Mistakes happen between BFRBs and rarely cross the BFRB boundary",
        "Row-normalised out-of-fold confusion, % of the true class; cells under 3 % are left blank.",
        top=1.05,
    )  # fmt: skip


def per_gesture() -> None:
    y, pred = _oof()
    y9 = np.minimum(y, C.N_BFRB)
    f1 = {m: f1_score(y9, np.minimum(p, C.N_BFRB), average=None) for m, p in pred.items()}
    order = np.argsort(f1["full"])
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.11)
    for i, c in enumerate(order):
        a, b = f1["imu"][c], f1["full"][c]
        ax.plot([a, b], [i, i], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        for v, color, label, side in ((a, ORANGE, "IMU only", -1), (b, BLUE, "All sensors", 1)):
            ax.scatter(
                v, i, s=80, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label if i == 0 else None
            )
            ax.text(
                v + side * 0.014,
                i,
                f"{v:.2f}",
                ha="right" if side < 0 else "left",
                va="center",
                color=MUTED,
                fontsize=9,
                bbox=LABEL_BOX,
            )
    ax.set_yticks(range(9), [SHORT[c] for c in order], color=INK)
    ax.set_xlim(min(0.35, f1["imu"].min() - 0.08), 1.05)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("F1, out-of-fold")
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.4)
    _save(
        fig, "per_gesture", "Where the optical sensors pay off",
        "F1 of the ensemble for each class of the competition metric.",
        top=1.1,
    )  # fmt: skip


FIGURES = {f.__name__: f for f in (signals, wear, validation_gap, models, confusion, per_gesture)}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
