
"""Shared scientific plotting and metrics.

All figures are built from saved experiment results, never illustrative numbers.
"""

from pathlib import Path
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, cohen_kappa_score

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
COLORS = ["#24557A", "#299C95", "#D9A441", "#C46A5A", "#806BA6", "#6A858C"]
PALETTE = dict(
    blue=COLORS[0], teal=COLORS[1], gold=COLORS[2], red=COLORS[3], purple=COLORS[4], gray="#7F8B93"
)


def set_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    selected = next(
        (
            f
            for f in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"]
            if f in names
        ),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [selected, "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#62717B",
            "axes.labelcolor": "#263944",
            "text.color": "#263944",
            "xtick.color": "#465861",
            "ytick.color": "#465861",
            "axes.prop_cycle": plt.cycler(color=COLORS),
            "grid.color": "#DCE3E7",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "figure.dpi": 120,
        }
    )


# 同一图形同时导出多种格式。
def savefig(fig, name, close=True):
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(FIGURES / f"{stem}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    if close:
        plt.close(fig)
    return FIGURES / f"{stem}.png"


def panel_label(ax, letter):
    ax.text(
        -0.1,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )


def write_json(path, value):
    def default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)

    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=default), encoding="utf-8"
    )


# 同时统计多目标平均和总体预测误差。
def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "r2_macro": float(r2_score(y, pred, multioutput="uniform_average")),
        "mae_macro": float(mean_absolute_error(y, pred)),
        "rmse_macro": float(np.sqrt(np.mean((y - pred) ** 2, axis=0)).mean()),
    }


# 先按四舍五入并截断到等级范围，再计算分类指标。
def grade_metrics(y, pred):
    truth = np.clip(np.floor(np.asarray(y) + 0.5), 0, 6).astype(int)
    grade = np.clip(np.floor(np.asarray(pred) + 0.5), 0, 6).astype(int)
    kappas = []
    for k in range(truth.shape[1]):
        if len(np.unique(np.r_[truth[:, k], grade[:, k]])) > 1:
            kappas.append(
                cohen_kappa_score(
                    truth[:, k], grade[:, k], weights="quadratic", labels=list(range(7))
                )
            )
    return {
        "grade_accuracy": float((grade == truth).mean()),
        "grade_within1": float((abs(grade - truth) <= 1).mean()),
        "grade_mae": float(abs(grade - truth).mean()),
        "qwk_macro": float(np.nanmean(kappas)),
    }


set_style()
