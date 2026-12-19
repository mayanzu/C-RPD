"""Generate all 5 publication-grade figures for the C-RPD manuscript with automated QA gates."""

from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

for p in (str(ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig  # noqa: E402
from crpd.controllers import (  # noqa: E402
    CRPDOptController,
    EKFRPDController,
    EmpBernsteinDROController,
    StaticRPDController,
    WDROCantelliController,
)
from crpd.env import MultiCellWPTMECEnv  # noqa: E402
from experiments.run_suite import bootstrap_ci  # noqa: E402

# Unified editorial semantic palette (shared across Fig. 1 and Figs. 2-5)
COLORS = {
    "C-RPD-Opt": "#0F4D92",       # deep sapphire (Track A hero)
    "C-RPD-GNN": "#1B7A58",       # forest emerald (Track B hero / calibrated projection)
    "C-RPD-GNN-Fast": "#1B7A58",  # forest emerald (fair-prior amortized surrogate)
    "C-RPD-FastPrior": "#0E7490", # deep cyan-teal (no-GAT ablation)
    "MAPPO-GAT-Safe": "#2563EB",  # royal blue (shielded RL)
    "WDRO-Cantelli": "#D97706",   # warm amber gold
    "EmpBernstein-DRO": "#B45309",# burnt sienna (bounded-support DRO)
    "EmpBernstein-Exp": "#C2410C",# deep burnt orange (symmetric decay EB-DRO)
    "StaticRPD": "#6BAED6",       # muted steel-sky blue
    "EKF-RPD": "#8E6C88",         # muted plum
    "LyDROO": "#8E6C88",          # muted plum
    "StaticRPD-FIFO": "#94A3B8",  # cool slate gray (legacy alias)
    "StaticRPD-K1": "#94A3B8",    # cool slate gray
    "BinaryOFDMA": "#475569",     # dark charcoal slate (high contrast vs FIFO)
    "BinaryOFDMA-Fair": "#64748B",# medium slate (fair-chassis binary ablation)
    "PPO-Lagrangian": "#8C6D62",  # muted taupe
    "NonRobustDPP": "#8E1B2B",    # editorial crimson (warning / violation)
    "SplitGreedy": "#8E1B2B",     # editorial crimson
    "MAPPO-GAT": "#8E1B2B",       # editorial crimson
    "MAPPO-GAT-Clip": "#7C3AED",  # royal violet (nominal action-clipped RL)
}

BLACK = "#111111"
INK = "#1E293B"
SPINE = "#334155"
MUTED = "#555555"
GRID = "#CBD5E1"
BG_FIELD = "#F6F6F6"
BG_SUBTLE = "#ECECEC"
BORDER_LIGHT = "#999999"
BORDER_FAINT = "#CCCCCC"
CRIMSON = "#8E1B2B"
SAPPHIRE = "#0F4D92"
EMERALD = "#1B7A58"
MM = 1.0 / 25.4


def configure_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Cambria", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 7.6,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.75,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": INK,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 6.3,
        "legend.frameon": False,
        "savefig.dpi": 600,
    })


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    # Keep plot backgrounds unobstructed (per design-theory sparse-tick standard)
    # so data callouts and direct annotations never intersect background grid strokes.
    ax.set_axisbelow(True)


def ci_mean_asym(vals: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, err_lo, err_hi) from 5000x asymmetric percentile bootstrap (never negative)."""
    if vals.size <= 1:
        return float(vals[0]), 0.0, 0.0
    m, lo, hi = bootstrap_ci(vals, n_boot=5000, seed=42)
    return m, max(m - lo, 0.0), max(hi - m, 0.0)


def ci_mean_half(vals: np.ndarray) -> tuple[float, float]:
    m, elo, ehi = ci_mean_asym(vals)
    return m, max(elo, ehi)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=10.0, fontweight="bold", va="bottom", ha="left", color=INK,
    )


def export_figure(fig: plt.Figure, stem: str, *, multipanel: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_base = FIG_DIR / stem
    fig.canvas.draw()
    if multipanel:
        # Compare distinct main panels in figure points. A secondary y axis
        # can occupy the same rectangle, and inset axes are outside this check.
        w, h = fig.get_size_inches() * 72.0
        panels = set()
        for ax in fig.axes:
            if not ax.get_visible() or ax.get_subplotspec() is None:
                continue
            bounds = ax.get_position().bounds
            panels.add(tuple(round(float(a*b), 4) for a,b in zip(bounds, [w,h,w,h])))
        boxes = np.array(sorted(panels))
        if len(boxes) != 2:
            raise ValueError(f"{stem}: expected two main panels, found {boxes}")
        deviations = np.ptp(boxes[:, 1:], axis=0)
        if np.max(deviations)>1.5 or boxes[0,0]+boxes[0,2]>boxes[1,0]+1.5:
            raise ValueError(f"{stem}: misaligned or overlapping main axes {boxes}")
        out_base.with_suffix(".alignment.json").write_text(json.dumps(
            {"panels_pt": boxes.tolist(), "max_deviation_pt": float(np.max(deviations)),
             "tolerance_pt": 1.5}, indent=2), encoding="utf-8")
    fig.savefig(str(out_base) + ".svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_base) + ".pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_base) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Editorial 3-Ink Multi-Cell WPT-MEC & Conformal Dual-Track Diagram
# (1 user unit = 1 pt on 516 x 274 pt canvas matching IEEE/journal double-col)
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(516 / 72.0, 274 / 72.0))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 516)
    ax.set_ylim(274, 0)  # Top-down coordinates matching 1:1 pt layout
    ax.axis("off")

    ax.add_patch(Rectangle((0, 0), 516, 274, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    def draw_arrow(
        p0: tuple[float, float],
        p1: tuple[float, float],
        color: str = BLACK,
        lw: float = 0.85,
        ls: str = "-",
        zorder: int = 5,
    ) -> None:
        ax.add_patch(FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>,head_length=3.6,head_width=2.1",
            color=color, linewidth=lw, linestyle=ls,
            shrinkA=0, shrinkB=0, zorder=zorder,
        ))

    def draw_quad_arc(
        p0: tuple[float, float],
        ctrl: tuple[float, float],
        p1: tuple[float, float],
        color: str,
        lw: float = 1.1,
        ls: str = "-",
        zorder: int = 5,
    ) -> None:
        path = MplPath([p0, ctrl, p1], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(FancyArrowPatch(
            path=path,
            arrowstyle="-|>,head_length=3.8,head_width=2.2",
            color=color, linewidth=lw, linestyle=ls,
            shrinkA=0, shrinkB=0, zorder=zorder,
        ))

    def draw_bs_tower(cx: float, base_y: float) -> None:
        top_y = base_y - 21.0
        mast = MplPath(
            [(cx - 6.5, base_y), (cx, top_y + 2.0), (cx + 6.5, base_y)],
            [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO],
        )
        ax.add_patch(PathPatch(mast, facecolor="none", edgecolor=BLACK, linewidth=0.95, zorder=4))
        ax.plot([cx - 4.8, cx + 4.8], [base_y - 5.5, base_y - 5.5], color=MUTED, lw=0.65, zorder=4)
        ax.plot([cx - 3.0, cx + 3.0], [base_y - 11.2, base_y - 11.2], color=MUTED, lw=0.65, zorder=4)
        ax.plot([cx - 5.6, cx + 4.2], [base_y - 1.0, base_y - 5.5], color=BORDER_LIGHT, lw=0.5, zorder=4)
        ax.plot([cx + 5.6, cx - 4.2], [base_y - 1.0, base_y - 5.5], color=BORDER_LIGHT, lw=0.5, zorder=4)
        ax.plot([cx, cx], [top_y + 2.0, top_y - 1.0], color=BLACK, lw=0.95, solid_capstyle="round", zorder=4)
        by = top_y - 1.7
        ax.add_patch(Circle((cx, by), 1.6, facecolor=BLACK, edgecolor="none", zorder=5))
        for r in (4.6, 7.8):
            dy = r * 0.65
            dx_in = r * 0.65
            dx_out = r * 1.04
            p_l = MplPath(
                [(cx - dx_in, by - dy), (cx - dx_out, by), (cx - dx_in, by + dy)],
                [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
            )
            p_r = MplPath(
                [(cx + dx_in, by - dy), (cx + dx_out, by), (cx + dx_in, by + dy)],
                [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
            )
            ax.add_patch(PathPatch(p_l, facecolor="none", edgecolor=MUTED, lw=0.72, zorder=4))
            ax.add_patch(PathPatch(p_r, facecolor="none", edgecolor=MUTED, lw=0.72, zorder=4))

    def draw_server_rack(x: float, y: float, w: float = 10.0, h: float = 15.0) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
            facecolor="#FFFFFF", edgecolor=BLACK, linewidth=0.7, zorder=4,
        ))
        for k in range(3):
            by = y + 2.0 + k * 4.0
            ax.add_patch(FancyBboxPatch(
                (x + 1.5, by), w - 3.0, 2.7, boxstyle="round,pad=0,rounding_size=0.35",
                facecolor=BG_SUBTLE, edgecolor=MUTED, linewidth=0.45, zorder=5,
            ))
            ax.add_patch(Circle(
                (x + w - 2.6, by + 1.35), 0.62,
                facecolor=BLACK if k == 0 else BORDER_LIGHT, edgecolor="none", zorder=6,
            ))

    def draw_iot_node(cx: float, cy: float, role: str = "idle", ant_side: str = "left") -> None:
        if role == "active":
            w, h, sw, stroke, core, ant_h = 20.5, 12.0, 0.95, SAPPHIRE, SAPPHIRE, 6.2
        elif role == "next":
            w, h, sw, stroke, core, ant_h = 20.5, 12.0, 0.95, CRIMSON, CRIMSON, 6.2
        else:
            w, h, sw, stroke, core, ant_h = 13.5, 8.2, 0.72, BORDER_LIGHT, BORDER_FAINT, 4.2

        x0, y0 = cx - w / 2.0, cy - h / 2.0
        ant_x = (x0 + 4.8) if ant_side == "left" else (x0 + w - 4.8)
        ax.plot(
            [ant_x, ant_x], [y0, y0 - ant_h],
            color=stroke, lw=0.85 if role != "idle" else 0.68, solid_capstyle="round", zorder=4,
        )
        ax.add_patch(Circle((ant_x, y0 - ant_h - 0.75), 1.05 if role != "idle" else 0.8, facecolor=stroke, zorder=5))

        if role != "idle":
            for px in (x0 + 2.5, x0 + w - 5.8):
                ax.add_patch(Rectangle((px, y0 - 1.35), 3.3, 1.35, facecolor=BLACK, edgecolor="none", zorder=4))
                ax.add_patch(Rectangle((px, y0 + h), 3.3, 1.35, facecolor=BLACK, edgecolor="none", zorder=4))

        ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={1.6 if role != 'idle' else 1.1}",
            facecolor="#FFFFFF", edgecolor=stroke, linewidth=sw, zorder=4,
        ))
        cw, ch = w * 0.44, h * 0.56
        ax.add_patch(FancyBboxPatch(
            (cx - cw / 2.0, cy - ch / 2.0), cw, ch, boxstyle="round,pad=0,rounding_size=0.45",
            facecolor=core, edgecolor="none", zorder=5,
        ))

    def draw_editorial_card(x: float, y: float, w: float, h: float, color: str, title: str, hh: float = 13.2) -> None:
        r = 2.0
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor="#FFFFFF", edgecolor=color, linewidth=0.78, zorder=2,
        ))
        hdr = MplPath(
            [
                (x + r, y), (x + w - r, y), (x + w, y), (x + w, y + r),
                (x + w, y + hh), (x, y + hh), (x, y + r), (x, y), (x + r, y),
            ],
            [
                MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
                MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
            ],
        )
        ax.add_patch(PathPatch(hdr, facecolor=color, edgecolor="none", zorder=3))
        ax.text(
            x + w / 2.0, y + hh / 2.0 + 0.3, title,
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#FFFFFF", zorder=4,
        )

    # =========================================================================
    # Panel (a): Left Column (x = 10..268)
    # =========================================================================
    ax.text(10, 12.2, "a", fontsize=8.0, fontweight="bold", color=BLACK, va="center")
    ax.text(19, 12.2, "MULTI-CELL WPT\u2013MEC NETWORK", fontsize=7.0, fontweight="bold", color=MUTED, va="center")
    ax.plot([10, 268], [20.2, 20.2], color=BLACK, lw=0.68)
    ax.text(
        10, 28.0, "Serving cell c \u00b7 interfering cell c\u2032 \u00b7 3GPP TR 38.901 InF",
        fontsize=5.6, style="italic", color=MUTED, va="center",
    )

    # Sharp #F6F6F6 spatial field frame
    ax.add_patch(Rectangle((10, 35.5), 258, 141.0, facecolor=BG_FIELD, edgecolor=BLACK, linewidth=0.75, zorder=1))

    # Serving cell c ellipse (wide enough to comfortably enclose inner RF labels)
    cell_b = Ellipse((160, 113.5), 210.0, 112.0, facecolor="#FFFFFF", edgecolor=BORDER_LIGHT, linewidth=0.75, zorder=2)
    ax.add_patch(cell_b)
    ax.text(262, 46.0, "cell c", fontsize=5.7, style="italic", color=MUTED, ha="right", va="center", zorder=3)

    # Neighboring cell c'
    ax.add_patch(Ellipse((37, 66), 44.0, 32.0, facecolor="#FFFFFF", edgecolor="#888888", linestyle="--", lw=0.7, zorder=2))
    ax.text(37, 45.0, "cell c\u2032", fontsize=5.5, style="italic", color=MUTED, ha="center", va="center", zorder=3)
    draw_iot_node(36, 67.5, role="idle", ant_side="right")

    # Co-channel interference I_c(t)
    draw_quad_arc((54, 59), (98, 46), (144, 59), color=MUTED, lw=0.85, ls="--", zorder=4)
    ax.text(98, 42.5, r"Interf. $I_c(t)$", fontsize=6.4, color=MUTED, ha="center", va="center", zorder=5)

    # BS Tower + Co-located Edge Server & Cell Queue Box
    ax.text(160, 45.0, "Base station (BS)", fontsize=6.1, fontweight="bold", color=BLACK, ha="center", va="center", zorder=5)
    draw_bs_tower(160, 82.0)
    ax.add_patch(Rectangle((112, 82.0), 96.0, 23.0, facecolor="#FFFFFF", edgecolor=BLACK, linewidth=0.75, zorder=4))
    draw_server_rack(115.5, 86.0, w=10.0, h=15.0)
    ax.text(128.5, 91.2, "Edge", fontsize=5.3, fontweight="bold", color=BLACK, va="center", zorder=5)
    ax.text(128.5, 98.0, "server", fontsize=5.3, color=MUTED, va="center", zorder=5)
    ax.plot([152, 152], [85.5, 101.5], color=BORDER_FAINT, lw=0.7, zorder=5)
    ax.text(180, 88.0, "Cell UEs", fontsize=5.3, fontweight="bold", color=MUTED, ha="center", va="center", zorder=5)

    for idx, (qlbl, qfill, qec, qink) in enumerate([
        ("k", "#FFFFFF", SAPPHIRE, SAPPHIRE),
        ("j*", "#FFFFFF", CRIMSON, CRIMSON),
        ("...", BG_FIELD, BORDER_LIGHT, MUTED),
    ]):
        qx = 156.0 + idx * 16.5
        ax.add_patch(FancyBboxPatch(
            (qx, 92.2), 14.8, 10.2, boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=qfill, edgecolor=qec, linewidth=0.7, zorder=5,
        ))
        ax.text(qx + 7.4, 97.4, qlbl, fontsize=5.5, fontweight="bold", color=qink, ha="center", va="center", zorder=6)

    # Idle flank devices
    draw_iot_node(74, 117, role="idle", ant_side="left")
    draw_iot_node(246, 117, role="idle", ant_side="right")

    # Active UE k (Sapphire) & Waiting UE j (Crimson)
    draw_iot_node(126, 132, role="active", ant_side="left")
    ax.text(126, 147.0, "Active UE k", fontsize=5.7, fontweight="bold", color=SAPPHIRE, ha="center", va="center", zorder=5)
    ax.text(126, 155.5, "local x, offload y", fontsize=5.3, color=MUTED, ha="center", va="center", zorder=5)

    draw_iot_node(194, 132, role="next", ant_side="right")
    ax.text(194, 147.0, "Waiting UE j*", fontsize=5.7, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    ax.text(194, 155.5, "harvests DL WPT", fontsize=5.3, color=CRIMSON, ha="center", va="center", zorder=5)

    # Curved 5.8 GHz UL & 915 MHz DL WPT arcs
    draw_quad_arc((120, 118), (82, 82), (146, 63), color=SAPPHIRE, lw=1.15, ls="-", zorder=4)
    ax.text(97, 89.5, "UL y bits", fontsize=5.6, fontweight="bold", color=SAPPHIRE, ha="right", va="center", zorder=5)
    ax.text(97, 97.5, "5.8 GHz", fontsize=5.3, color=MUTED, ha="right", va="center", zorder=5)

    draw_quad_arc((176, 63), (238, 84), (200, 118), color=CRIMSON, lw=1.15, ls="--", zorder=4)
    ax.text(222, 89.5, r"DL $E^{\mathrm{harv}}$", fontsize=6.4, fontweight="bold", color=CRIMSON, ha="left", va="center", zorder=5)
    ax.text(222, 97.5, "915 MHz", fontsize=5.3, color=CRIMSON, ha="left", va="center", zorder=5)

    # Open editorial legend below spatial field
    ax.text(
        10, 187.5,
        "Coupled multi-UE dispatch with EH-gated DL WPT pre-charging.",
        fontsize=5.5, style="italic", color=MUTED, va="center",
    )
    ax.plot([10, 23], [198.5, 198.5], color=SAPPHIRE, lw=1.15, solid_capstyle="round")
    ax.text(26.5, 198.5, "5.8 GHz UL offload", fontsize=5.5, color=BLACK, va="center")
    ax.plot([106, 119], [198.5, 198.5], color=CRIMSON, lw=1.15, linestyle="--", solid_capstyle="round")
    ax.text(122.5, 198.5, "915 MHz DL WPT", fontsize=5.5, color=CRIMSON, va="center")
    ax.plot([196, 208], [198.5, 198.5], color=MUTED, lw=0.85, linestyle="--", solid_capstyle="round")
    ax.text(211.5, 198.5, r"Interf. $I_c(t)$", fontsize=6.3, color=MUTED, va="center")

    # =========================================================================
    # Cross-panel orthogonal bridge (x = 268..288)
    # =========================================================================
    ax.plot([268, 278, 278], [108, 108, 56], color=BLACK, lw=0.85, zorder=4)
    draw_arrow((278, 56), (287.5, 56), color=BLACK, lw=0.85)
    ax.text(278, 118.5, "Noisy\nobs.", fontsize=5.3, color=MUTED, ha="center", va="center", linespacing=1.15)

    # =========================================================================
    # Panel (b): Right Column (x = 288..506, width = 218 pt)
    # =========================================================================
    ax.text(288, 12.2, "b", fontsize=8.0, fontweight="bold", color=BLACK, va="center")
    ax.text(297, 12.2, "CONFORMAL DUAL-TRACK DISPATCH", fontsize=7.0, fontweight="bold", color=MUTED, va="center")
    ax.plot([288, 506], [20.2, 20.2], color=BLACK, lw=0.68)

    # Card 1: Dual-Channel DtACI Calibration (Crimson)
    draw_editorial_card(288, 27, 218, 57, CRIMSON, "1. Dual-Channel DtACI Calibration")
    # Battery-shaped uncertainty gauge (clean tint + explicit micro-strokes away from text pill)
    ax.add_patch(Rectangle((493, 48.0), 3.0, 6.0, facecolor=BORDER_LIGHT, edgecolor=MUTED, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((297, 45.0), 78.0, 12.0, facecolor="#FFFFFF", edgecolor=BLACK, lw=0.72, zorder=3))
    ax.add_patch(Rectangle((375, 45.0), 38.0, 12.0, facecolor="#FDECEE", edgecolor=CRIMSON, lw=0.72, zorder=3))
    for hx in np.arange(377.0, 412.0, 4.5):
        if hx < 381.0 or hx > 406.0:
            ax.plot([hx, min(hx + 3.0, 412.0)], [56.5, 45.5], color="#D99AA6", lw=0.55, zorder=3)
    ax.add_patch(Rectangle((413, 45.0), 36.0, 12.0, facecolor="#FFFFFF", edgecolor=CRIMSON, linestyle="--", lw=0.72, zorder=3))
    ax.add_patch(Rectangle((449, 45.0), 44.0, 12.0, facecolor=BG_FIELD, edgecolor=BORDER_LIGHT, lw=0.65, zorder=3))
    ax.plot([413, 413], [43.2, 58.8], color=BLACK, lw=1.05, zorder=5)

    ax.text(336, 51.0, r"$B^{\mathrm{usable}}$", fontsize=6.4, color=BLACK, ha="center", va="center", zorder=5)
    ax.text(394, 51.0, r"$-q_B(t)$", fontsize=6.1, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=6)
    ax.text(431, 51.0, r"$+q_B(t)$", fontsize=6.1, color=CRIMSON, ha="center", va="center", zorder=5)
    ax.text(471, 51.0, "unavail.", fontsize=5.3, color=MUTED, ha="center", va="center", zorder=5)

    for tx, lbl, col, fw, fsz in [
        (297, "0", BLACK, "normal", 5.3),
        (375, r"$B^{\mathrm{usable}}$", BLACK, "normal", 6.2),
        (413, r"$\hat{B}$", BLACK, "bold", 7.3),
        (449, r"$\hat{B}+q_B$", CRIMSON, "normal", 6.8),
        (493, r"$B_{\max}$", BLACK, "normal", 6.2),
    ]:
        ha = "left" if tx == 297 else ("right" if tx == 493 else "center")
        ax.text(tx, 65.5, lbl, fontsize=fsz, color=col, fontweight=fw, ha=ha, va="center", zorder=5)

    ax.text(
        397, 77.2,
        r"Fixed-Share experts $\cdot$ $B^{\mathrm{usable}} = [\hat{B} - q_B(t)]_+$ $\cdot$ rate scale $\rho_R(t)$",
        fontsize=6.8, color=CRIMSON, ha="center", va="center", zorder=5,
    )

    # Branched connectors Card 1 -> Dual Track
    ax.plot([397, 397], [84.0, 88.5], color=BLACK, lw=0.82, zorder=4)
    ax.plot([340.5, 453.5], [88.5, 88.5], color=BLACK, lw=0.82, zorder=4)
    draw_arrow((340.5, 88.5), (340.5, 93.6), color=SAPPHIRE, lw=0.85)
    draw_arrow((453.5, 88.5), (453.5, 93.6), color=EMERALD, lw=0.85)

    # Card 2A & 2B: Side-by-Side Dual Tracks (y = 94..148)
    draw_editorial_card(288, 94, 105, 54, SAPPHIRE, "2A. Track A: C-RPD-Opt")
    for idx, line in enumerate([
        "Training-free solver",
        "Dual-queue Lyapunov",
        "Closed-form power p*",
        "EH-gated pre-charge",
    ]):
        ax.text(340.5, 114.5 + idx * 8.4, line, fontsize=5.3, color=INK, ha="center", va="center", zorder=4)

    draw_editorial_card(401, 94, 105, 54, EMERALD, "2B. Track B: C-RPD-GNN")
    for idx, line in enumerate([
        "8-feat cross-cell GAT",
        "Near-zero prior residual",
        "Interference aware",
        r"$\mathcal{O}(nd^2\!+\!n^2d)$ GAT, $\mathcal{O}(n)$ proj.",
    ]):
        ax.text(453.5, 114.5 + idx * 8.4, line, fontsize=5.3 if idx < 3 else 5.1, color=INK, ha="center", va="center", zorder=4)

    # Twin vertical connectors -> Card 3
    draw_arrow((340.5, 148.0), (340.5, 157.5), color=SAPPHIRE, lw=0.85)
    draw_arrow((453.5, 148.0), (453.5, 157.5), color=EMERALD, lw=0.85)

    # Card 3: SafeProjectionLayer & Workload Split (Forest Emerald)
    draw_editorial_card(288, 158, 218, 53, EMERALD, "3. SafeProjectionLayer & Workload Split")
    ax.add_patch(Rectangle((297, 176.0), 76.0, 11.5, facecolor="#FFFFFF", edgecolor=BLACK, lw=0.72, zorder=3))
    ax.add_patch(Rectangle((373, 176.0), 70.0, 11.5, facecolor=BG_SUBTLE, edgecolor=BLACK, lw=0.72, zorder=3))
    ax.add_patch(Rectangle((443, 176.0), 54.0, 11.5, facecolor="#F5F5F5", edgecolor="#888888", lw=0.68, zorder=3))
    for hx in np.arange(445.0, 495.0, 5.0):
        if hx < 454.0 or hx > 484.0:
            ax.plot([hx, min(hx + 3.0, 496.0)], [187.0, 176.5], color="#CCCCCC", lw=0.55, zorder=3)
    ax.text(335, 181.8, "x local", fontsize=5.5, color=BLACK, ha="center", va="center", zorder=5)
    ax.text(408, 181.8, "y offload", fontsize=5.5, color=BLACK, ha="center", va="center", zorder=5)
    ax.text(470, 181.8, "G \u2212 q", fontsize=5.3, color=MUTED, ha="center", va="center", zorder=6)

    ax.text(
        397, 196.2,
        r"Energy: $\hat{E}_k^{\mathrm{dev}}(x, y, p^*) \leq B_k^{\mathrm{usable}}$ (coupled RF & CPU)",
        fontsize=6.2, color=EMERALD, ha="center", va="center", zorder=5,
    )
    ax.text(
        397, 204.8,
        r"Deadline: $\max\{\chi x/f,\, y/\hat{R}_k^{\mathrm{wc}} + \chi y/F\} \leq T$ (feasible on calibrated set)",
        fontsize=5.45, color=EMERALD, fontweight="bold", ha="center", va="center", zorder=5,
    )

    # =========================================================================
    # Full-Width 4-Stage Closed-Loop Lifecycle Strip (y = 220..254)
    # =========================================================================
    ax.add_patch(Rectangle((10, 220), 496, 34, facecolor="#FFFFFF", edgecolor=BLACK, linewidth=0.75, zorder=2))
    stages = [
        (70, CRIMSON, "DtACI guardband", r"Adaptive $q_B(t)$ & $\rho_R(t)$"),
        (194, SAPPHIRE, "Dual-track dispatch", "C-RPD-Opt or C-RPD-GNN"),
        (318, EMERALD, "Projected split & WPT", "Fixed target, RF capped"),
        (444, BLACK, "Delayed feedback", r"$B$: attempts, $R$: actual TX"),
    ]
    for sx, col, stitle, ssub in stages:
        ax.text(sx, 232.0, stitle, fontsize=6.1, fontweight="bold", color=col, ha="center", va="center", zorder=3)
        ax.text(sx, 243.8, ssub, fontsize=5.6, color=col if col != BLACK else MUTED, ha="center", va="center", zorder=3)

    for ax0, ax1 in ((124, 140), (248, 264), (372, 388)):
        draw_arrow((ax0, 232.0), (ax1, 232.0), color=BLACK, lw=0.85)

    # Editorial footnote (Sections 3 and 4 notation)
    ax.text(
        10, 265.0,
        "Conceptual multi-cell C-RPD system model; cell geometry, RF links, and adaptive DtACI guardbands match Sections 3 and 4 notation.",
        fontsize=5.5, style="italic", color=MUTED, va="center",
    )

    export_figure(fig, "fig1_architecture", multipanel=False)


# ---------------------------------------------------------------------------
# Figure 2: E1 (Channel Regimes) & E2 (Fair Uncertainty Calibration)
# ---------------------------------------------------------------------------
def build_fig2_e1_e2() -> None:
    df1 = pd.read_csv(RESULTS_DIR / "e1_results.csv").sort_values("seed", kind="stable")
    df2 = pd.read_csv(RESULTS_DIR / "e2_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 80 * MM), gridspec_kw={"wspace": 0.26})
    bar_kw = {
        "edgecolor": SPINE,
        "linewidth": 0.55,
        "error_kw": {"elinewidth": 0.85, "ecolor": SPINE, "capthick": 0.75},
        "capsize": 2.0,
    }

    # Panel a: E1 Work% across 3GPP InF-SL and InF-DL
    ax = axes[0]
    style_grid(ax, "y")
    policies_e1 = ["C-RPD-Opt", "StaticRPD", "StaticRPD-K1", "BinaryOFDMA", "NonRobustDPP"]
    channels = ["3gpp_inf_sl", "3gpp_inf_dl"]
    ch_labels = ["3GPP InF-SL", "3GPP InF-DL"]
    x_pos = np.array([0.0, 1.12])
    width = 0.168
    max_y1 = 12.0
    for idx, pol in enumerate(policies_e1):
        means, elo, ehi, viols = [], [], [], []
        pol_keys = ["StaticRPD-K1", "StaticRPD-FIFO"] if pol == "StaticRPD-K1" else [pol]
        for ch in channels:
            sub = df1[(df1["channel"] == ch) & (df1["policy"].isin(pol_keys))]
            m, lo_e, hi_e = ci_mean_asym(sub["work_pct"].to_numpy(float))
            means.append(m)
            elo.append(lo_e)
            ehi.append(hi_e)
            viols.append(float(sub["battery_viol_pct"].mean()))
            max_y1 = max(max_y1, m + hi_e)
        offset = (idx - 2.0) * width
        hatch = "///" if pol == "StaticRPD-K1" else None
        bars = ax.bar(
            x_pos + offset, means, width=width * 0.88, yerr=[elo, ehi],
            color=COLORS[pol], label=pol, hatch=hatch, zorder=3, **bar_kw,
        )
        for bi, b in enumerate(bars):
            v = viols[bi]
            v_txt = f"{v:.0f}%" if v >= 10 else f"{v:.1f}%"
            txt_col = SAPPHIRE if pol == "C-RPD-Opt" else (CRIMSON if v >= 10 else "#475569")
            fw = "bold" if (pol == "C-RPD-Opt" or v >= 10) else "normal"
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + ehi[bi] + max_y1 * 0.03,
                v_txt, ha="center", va="bottom", fontsize=5.3,
                color=txt_col, fontweight=fw,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(ch_labels)
    ax.set_xlim(-0.52, 1.64)
    ax.set_ylabel("Completed Workload (%)")
    y_top1 = float(np.ceil((max_y1 * 1.24) / 5.0) * 5.0)
    ax.set_ylim(0, y_top1)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, columnspacing=0.8, handletextpad=0.32, handlelength=1.1, fontsize=6.0,
    )
    ax.set_title("E1: Work and Battery Violations", pad=28)
    add_panel_label(ax, "a", x=-0.14, y=1.22)

    # Panel b: E2 Fair Controlled-Variable Battery Violation%
    ax = axes[1]
    style_grid(ax, "y")
    policies_e2 = [p for p in ("C-RPD-Opt", "WDRO-Cantelli", "EmpBernstein-DRO", "EKF-RPD", "StaticRPD", "NonRobustDPP") if p in set(df2["policy"])]
    drifts = ["stationary", "step", "sinusoidal"]
    drift_labels = ["Stationary", "Step Drift", "Sinusoidal"]
    x_pos2 = np.array([0.0, 1.15, 2.30])
    n_p2 = len(policies_e2)
    width2 = 0.84 / max(n_p2, 1)
    for idx, pol in enumerate(policies_e2):
        means, errs = [], []
        for dr in drifts:
            sub = df2[(df2["drift_mode"] == dr) & (df2["policy"] == pol)]
            m, e = ci_mean_half(sub["battery_viol_pct"].to_numpy(float))
            means.append(m)
            errs.append(e)
        offset = (idx - 0.5 * (n_p2 - 1)) * width2
        hatch = "///" if pol == "EmpBernstein-DRO" else None
        lbl_pol = "EKF-RPD (Adap.)" if pol == "EKF-RPD" else pol
        bars = ax.bar(
            x_pos2 + offset, means, width=width2 * 0.86, yerr=errs,
            color=COLORS[pol], label=lbl_pol, hatch=hatch, zorder=3, **bar_kw,
        )
        for bi, b in enumerate(bars):
            cx = b.get_x() + b.get_width() / 2
            top_y = b.get_height() + errs[bi]
            if pol == "C-RPD-Opt":
                ax.text(
                    cx, top_y + 1.4, f"{means[bi]:.1f}%",
                    ha="center", va="bottom", fontsize=5.1,
                    color=SAPPHIRE, fontweight="bold",
                )
            elif pol == "WDRO-Cantelli":
                y_lbl = top_y + (9.0 if bi != 1 else 10.5)
                ax.plot([cx, cx - 0.02], [top_y + 0.8, y_lbl - 1.4], color="#64748B", linewidth=0.55, zorder=2)
                ax.text(
                    cx - 0.02, y_lbl, f"{means[bi]:.1f}%",
                    ha="center", va="bottom", fontsize=4.9, color="#B45309", fontweight="normal",
                )
            elif pol == "EmpBernstein-DRO" and means[bi] < 12.0:
                y_lbl = max(top_y + 23.0, 23.5)
                ax.plot([cx, cx], [top_y + 0.8, y_lbl - 1.4], color="#64748B", linewidth=0.55, zorder=2)
                ax.text(
                    cx, y_lbl, f"{means[bi]:.1f}%",
                    ha="center", va="bottom", fontsize=4.9, color="#92400E", fontweight="normal",
                )
            elif pol == "StaticRPD" and bi == 0:
                y_lbl = top_y + 33.0
                x_lbl = cx - 0.03
                ax.plot([cx, x_lbl], [top_y + 0.8, y_lbl - 1.4], color="#64748B", linewidth=0.55, zorder=2)
                ax.text(
                    x_lbl, y_lbl, f"{means[bi]:.1f}%",
                    ha="center", va="bottom", fontsize=4.9, color="#475569",
                )

    ax.set_xticks(x_pos2)
    ax.set_xticklabels(drift_labels)
    ax.set_xlim(-0.56, 2.86)
    ax.set_ylabel("Battery Violation Rate (%)")
    ax.set_ylim(0, 92.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, columnspacing=0.65, handletextpad=0.28, handlelength=1.05, fontsize=5.5,
    )
    ax.set_title("E2: Battery Violations under Drift", pad=28)
    add_panel_label(ax, "b", x=-0.14, y=1.22)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.13, wspace=0.26)
    export_figure(fig, "fig2_e1_e2_fair", multipanel=True)


# ---------------------------------------------------------------------------
# Figure 3: Slot-by-Slot DtACI Tracking Dynamics Under Step Drift
# ---------------------------------------------------------------------------
def build_fig3_dtaci_dynamics() -> None:
    phys = PhysicalConfig()
    chan = ChannelConfig(model="3gpp_inf_sl", legacy_inf_clutter=True)
    sim = SimConfig(
        cells=4, users=40, slots=300, arrival_rate=0.08,
        drift_mode="step", rate_error_bound=0.15, seed=7,
    )

    traces: dict[str, dict[str, list[float]]] = {}
    slots_axis = np.arange(sim.slots)
    step_slot = sim.slots // 3
    true_delta_uj = np.array([5.0 if t < step_slot else 20.0 for t in range(sim.slots)])

    for name in ("C-RPD-Opt", "WDRO-Cantelli", "EmpBernstein-DRO", "EKF-RPD", "StaticRPD"):
        env = MultiCellWPTMECEnv(phys, chan, sim)
        obs = env.reset()
        if name == "C-RPD-Opt":
            ctrl = CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users)
        elif name == "WDRO-Cantelli":
            ctrl = WDROCantelliController(phys, alpha=0.01, window=200, adaptive_precharge=True, optimize_tx_power=True)
        elif name == "EmpBernstein-DRO":
            ctrl = EmpBernsteinDROController(phys, alpha=0.01, window=200, adaptive_precharge=True, optimize_tx_power=True)
        elif name == "EKF-RPD":
            ctrl = EKFRPDController(phys, sim.users, adaptive_precharge=True, optimize_tx_power=True)
        else:
            ctrl = StaticRPDController(
                phys, margin_j=phys.battery_estimation_error_j, rate_scale=0.90,
                adaptive_precharge=True, optimize_tx_power=True,
            )

        margins_uj: list[float] = []
        cum_viols_pct: list[float] = []
        done = False
        while not done:
            if name == "C-RPD-Opt":
                m_uj = ctrl.aci.bat_calibrators[0].predict_margin() * 1e6
            elif name in ("WDRO-Cantelli", "EmpBernstein-DRO"):
                m_uj = ctrl._current_margins()[0] * 1e6
            elif name == "EKF-RPD":
                m_uj = ctrl.ekf.current_margin_j() * 1e6
            else:
                m_uj = ctrl.margin_j * 1e6
            margins_uj.append(m_uj)

            dec = ctrl.act(obs)
            obs, fb, done = env.step(dec)
            ctrl.observe_feedback(fb)
            cum_viols_pct.append(100.0 * env.battery_violations / max(env.scheduled_user_steps, 1))
        traces[name] = {"margin": margins_uj, "viol": cum_viols_pct}
    print("[Fig3] 300-slot trace (4c, 40u, seed 7) final BatViol%:", {k: round(v["viol"][-1], 2) for k, v in traces.items()})

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 76 * MM), gridspec_kw={"wspace": 0.26})

    def decorate_regimes(ax: plt.Axes) -> None:
        style_grid(ax, "y")
        ax.axvspan(100, 306, color="#FFF7ED", alpha=0.95, zorder=0)
        ax.axvline(100, color="#C2410C", linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
        ax.text(
            50.0, 0.96, "Stationary",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=5.8, color="#64748B", fontweight="bold",
        )
        ax.text(
            200.0, 0.96, r"Step drift ($t \geq 100$)",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.0, color=CRIMSON, fontweight="bold",
        )
        ax.set_xlabel("Time Slot $t$")
        ax.set_xlim(-6, 306)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300])

    # Panel a: Online battery margin tracking (all adaptive methods share aligned 35 uJ domain cap)
    ax = axes[0]
    decorate_regimes(ax)
    ax.axhline(35.0, color="#94A3B8", linestyle="-.", linewidth=0.75, alpha=0.8, zorder=1)
    ax.text(106, 35.8, r"Aligned cap $\delta_{\max}=35\,\mu\mathrm{J}$", fontsize=5.2, color="#64748B", va="bottom", ha="left")
    ax.plot(slots_axis, traces["EKF-RPD"]["margin"], color=COLORS["EKF-RPD"], linewidth=1.40, label="EKF-RPD (Adap.)", zorder=3)
    ax.plot(slots_axis, traces["StaticRPD"]["margin"], color=COLORS["StaticRPD"], linewidth=1.55, linestyle=":", label="StaticRPD", zorder=6)
    ax.plot(slots_axis, traces["EmpBernstein-DRO"]["margin"], color=COLORS["EmpBernstein-DRO"], linewidth=1.35, linestyle="-.", label="EmpBernstein-DRO", zorder=4)
    ax.plot(slots_axis, traces["WDRO-Cantelli"]["margin"], color=COLORS["WDRO-Cantelli"], linewidth=1.50, linestyle="--", label="WDRO-Cantelli", zorder=4)
    ax.plot(slots_axis, traces["C-RPD-Opt"]["margin"], color=COLORS["C-RPD-Opt"], linewidth=1.85, label="C-RPD-Opt", zorder=5)
    ax.plot(
        slots_axis, true_delta_uj, color=INK, linestyle="--", dashes=(4.2, 2.0),
        linewidth=1.4, label="True bound (\u03bcJ)", zorder=7,
    )
    ax.set_ylabel("Battery Margin $q_B(t)$ (\u03bcJ)", fontsize=7.6)
    ax.set_ylim(0, 42.5)
    ax.set_yticks([0, 10, 20, 30, 35, 40])
    ax.set_title("Online Battery Uncertainty Margin Tracking", pad=7)
    add_panel_label(ax, "a", x=-0.14, y=1.05)

    # Panel b: Cumulative physical battery violation rate
    ax = axes[1]
    decorate_regimes(ax)
    ax.plot(slots_axis, traces["EKF-RPD"]["viol"], color=COLORS["EKF-RPD"], linewidth=1.40, zorder=3)
    ax.plot(slots_axis, traces["StaticRPD"]["viol"], color=COLORS["StaticRPD"], linewidth=1.55, linestyle=":", zorder=4)
    ax.plot(slots_axis, traces["EmpBernstein-DRO"]["viol"], color=COLORS["EmpBernstein-DRO"], linewidth=1.35, linestyle="-.", zorder=4)
    ax.fill_between(slots_axis, 0, traces["C-RPD-Opt"]["viol"], color=COLORS["C-RPD-Opt"], alpha=0.08, zorder=1)
    ax.plot(slots_axis, traces["C-RPD-Opt"]["viol"], color=COLORS["C-RPD-Opt"], linewidth=2.0, zorder=5)
    ax.plot(
        slots_axis, traces["WDRO-Cantelli"]["viol"], color=COLORS["WDRO-Cantelli"],
        linestyle="--", linewidth=1.50, marker="o", markevery=30, ms=3.4,
        markerfacecolor="white", markeredgewidth=0.95, zorder=6,
    )
    ax.set_ylabel("Cumulative Battery Violation Rate (%)")
    ax.set_ylim(-3.8, 92.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("Cumulative Battery Viol. (300-Slot Trace)", pad=7)
    add_panel_label(ax, "b", x=-0.14, y=1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    order = [5, 4, 3, 2, 1, 0]
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.53, 0.99),
        ncol=6, frameon=False, columnspacing=0.75, handletextpad=0.3, fontsize=5.8,
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.77, bottom=0.15, wspace=0.26)
    export_figure(fig, "fig3_dtaci_dynamics", multipanel=True)


# ---------------------------------------------------------------------------
# Figure 4: Real Open-Source Traces (E3 Alibaba+EUA & E4 BUPT Shanghai)
# ---------------------------------------------------------------------------
def build_fig4_real_traces() -> None:
    df3 = pd.read_csv(RESULTS_DIR / "e3_results.csv")
    df4 = pd.read_csv(RESULTS_DIR / "e4_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 76 * MM), gridspec_kw={"wspace": 0.33})

    # Panel a: E3 horizontal bars + individual seed dots
    ax = axes[0]
    style_grid(ax, "x")
    cand_e3 = ["SplitGreedy", "BinaryOFDMA", "BinaryOFDMA-Fair", "StaticRPD", "C-RPD-Opt", "C-RPD-GNN", "C-RPD-GNN-Fast"]
    policies_e3 = [p for p in cand_e3 if p in set(df3["policy"])]
    y_pos = np.arange(len(policies_e3))
    means, errs, viols = [], [], []
    for pol in policies_e3:
        sub = df3[df3["policy"] == pol]
        m, e = ci_mean_half(sub["work_pct"].to_numpy(float))
        means.append(m)
        errs.append(e)
        viols.append(float(sub["battery_viol_pct"].mean()))

    bars = ax.barh(
        y_pos, means, xerr=errs, height=0.58, capsize=2.0,
        color=[COLORS[p] for p in policies_e3], edgecolor=SPINE, linewidth=0.55,
        error_kw={"elinewidth": 0.85, "ecolor": SPINE, "capthick": 0.75}, zorder=3,
    )
    for idx, b in enumerate(bars):
        if policies_e3[idx] == "BinaryOFDMA-Fair":
            b.set_hatch("///")
    max_pts: list[float] = []
    for idx, pol in enumerate(policies_e3):
        pts = df3[df3["policy"] == pol]["work_pct"].to_numpy(float)
        max_pts.append(float(np.max(pts)) if pts.size > 0 else means[idx])
        jit = np.linspace(-0.08, 0.08, len(pts))
        ax.scatter(
            pts, np.full_like(pts, y_pos[idx]) + jit,
            s=11, facecolor="white", edgecolor=INK, linewidth=0.6, alpha=0.9, zorder=5,
        )

    for idx, b in enumerate(bars):
        label_str = f"{means[idx]:.2f}% (BV: {viols[idx]:.2f}%)"
        txt_col = CRIMSON if viols[idx] > 2.0 else INK
        x_anchor = max(b.get_width() + errs[idx], max_pts[idx]) + 0.85
        ax.text(
            x_anchor, b.get_y() + b.get_height() / 2,
            label_str, va="center", ha="left", fontsize=5.3,
            color=txt_col, fontweight="bold", zorder=6,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(policies_e3, fontsize=6.2)
    ax.set_xlabel("Completed Workload (%)")
    max_bar = max([m + e for m, e in zip(means, errs)] + max_pts + [5.0])
    x_right3 = float(np.ceil((max_bar * 2.15) / 2.0) * 2.0)
    ax.set_xlim(0, max(x_right3, 12.0))
    ax.set_title("E3: Alibaba v2023 + EUA Split Inference", pad=8)
    add_panel_label(ax, "a", x=-0.22, y=1.05)

    # Panel b: E4 Pareto Frontier (BUPT Shanghai Trace + Step Drift, 60-Ep Fair-Prior RL)
    ax = axes[1]
    style_grid(ax, "both")
    cand_e4 = (
        "StaticRPD", "LyDROO", "PPO-Lagrangian", "MAPPO-GAT", "MAPPO-GAT-Clip",
        "WDRO-Cantelli", "EmpBernstein-DRO", "EmpBernstein-Exp", "MAPPO-GAT-Safe",
        "C-RPD-FastPrior", "C-RPD-GNN-Fast", "C-RPD-GNN", "C-RPD-Opt",
    )
    all_e4_pols = [p for p in cand_e4 if p in set(df4["policy"])]
    y_vals_e4 = [float(df4[df4["policy"] == p]["work_pct"].mean()) for p in all_e4_pols]
    y_lo4 = 0.0
    y_hi4 = max(y_vals_e4) + 5.2
    # Explicitly shade the 2% coupled conformal target band (alpha_B + alpha_R = 2%)
    safe_box = FancyBboxPatch(
        (0.0, y_lo4), 2.0, y_hi4 - y_lo4, boxstyle="square,pad=0",
        facecolor="#D1FAE5", edgecolor="none", alpha=0.85, zorder=0,
    )
    ax.add_patch(safe_box)
    ax.axvline(2.0, linestyle="--", color=EMERALD, linewidth=0.95, alpha=0.85, zorder=1)
    ax.text(
        3.2, y_hi4 - 0.5, r"Battery target: $2\%$",
        ha="left", va="top", fontsize=5.3, style="italic",
        color=EMERALD, fontweight="bold", zorder=1,
    )

    markers = {
        "C-RPD-Opt": "o", "C-RPD-GNN": "s", "C-RPD-GNN-Fast": "s", "C-RPD-FastPrior": "d",
        "MAPPO-GAT-Safe": "h", "MAPPO-GAT-Clip": "p", "WDRO-Cantelli": "*",
        "EmpBernstein-DRO": "X", "EmpBernstein-Exp": "<",
        "StaticRPD": "^", "LyDROO": "D", "PPO-Lagrangian": "v", "MAPPO-GAT": "P",
    }
    pts_e4 = []
    for pol in all_e4_pols:
        sub = df4[df4["policy"] == pol]
        xm, xlo, xhi = ci_mean_asym(sub["battery_viol_pct"].to_numpy(float))
        ym, ylo, yhi = ci_mean_asym(sub["work_pct"].to_numpy(float))
        pts_e4.append((pol, xm, xlo, xhi, ym, ylo, yhi))
        if pol == "C-RPD-Opt":
            ax.errorbar(
                xm, ym, xerr=[[xlo], [xhi]], yerr=[[ylo], [yhi]], fmt="o", markersize=7.8,
                markerfacecolor="white", markeredgecolor=COLORS[pol], markeredgewidth=1.6,
                ecolor=SPINE, elinewidth=0.8, capsize=2.0, zorder=5,
            )
        elif pol in ("C-RPD-GNN", "C-RPD-GNN-Fast"):
            ax.errorbar(
                xm, ym, xerr=[[xlo], [xhi]], yerr=[[ylo], [yhi]], fmt="s", markersize=4.8,
                markerfacecolor=COLORS[pol], markeredgecolor=INK, markeredgewidth=0.55,
                ecolor=SPINE, elinewidth=0.8, capsize=1.8, zorder=6,
            )
        else:
            ax.errorbar(
                xm, ym, xerr=[[xlo], [xhi]], yerr=[[ylo], [yhi]], fmt=markers.get(pol, "o"), markersize=5.2,
                markerfacecolor=COLORS[pol], markeredgecolor=INK, markeredgewidth=0.55,
                ecolor=SPINE, elinewidth=0.8, capsize=1.8, zorder=4,
            )

    left_pts = sorted([p for p in pts_e4 if p[1] <= 20.0], key=lambda t: t[4], reverse=True)
    right_pts = sorted([p for p in pts_e4 if p[1] > 20.0], key=lambda t: t[4], reverse=True)
    span_y = max(y_hi4 - y_lo4, 1.0)
    left_ys = np.linspace(y_hi4 - 0.14 * span_y, y_lo4 + 0.24 * span_y, len(left_pts)) if len(left_pts) > 1 else [left_pts[0][4]]
    right_ys = np.linspace(y_hi4 - 0.14 * span_y, y_lo4 + 0.08 * span_y, len(right_pts)) if len(right_pts) > 1 else [right_pts[0][4]]
    for (pol, xm, _, _, ym, _, _), ty in zip(left_pts, left_ys):
        ax.annotate(
            pol, xy=(xm, ym), xytext=(11.0, float(ty)),
            fontsize=4.7, fontweight="bold", color=COLORS[pol],
            va="center", ha="left", zorder=7,
            arrowprops={"arrowstyle": "-", "relpos": (0.0, 0.5), "color": "#64748B", "lw": 0.55, "shrinkA": 2, "shrinkB": 3.5},
        )
    for (pol, xm, _, _, ym, _, _), ty in zip(right_pts, right_ys):
        if pol == "MAPPO-GAT-Clip":
            tx, ty_adj, ha, rpos = 67.5, 21.0, "left", (0.0, 0.5)
        elif pol == "PPO-Lagrangian":
            tx, ty_adj, ha, rpos = 67.5, 13.5, "left", (0.0, 0.5)
        elif pol == "MAPPO-GAT":
            tx, ty_adj, ha, rpos = 67.5, 6.0, "left", (0.0, 0.5)
        elif pol == "StaticRPD":
            tx, ty_adj, ha, rpos = 63.0, min(y_hi4 - 0.06 * span_y, ym + 1.2), "left", (0.0, 0.5)
        elif pol == "LyDROO":
            tx, ty_adj, ha, rpos = 63.0, max(y_lo4 + 0.60 * span_y, ym - 4.0), "left", (0.0, 0.5)
        else:
            tx, ty_adj, ha, rpos = 63.0, float(ty), "left", (0.0, 0.5)
        ax.annotate(
            pol, xy=(xm, ym), xytext=(tx, ty_adj),
            fontsize=4.8, fontweight="bold", color=COLORS[pol],
            va="center", ha=ha, zorder=7,
            arrowprops={"arrowstyle": "-", "relpos": rpos, "color": "#64748B", "lw": 0.55, "shrinkA": 2, "shrinkB": 3.5},
        )

    ax.set_xlabel("Battery Violation Rate (%)")
    ax.set_ylabel("Completed Workload (%)")
    ax.set_xlim(-3.0, 96.0)
    ax.set_ylim(y_lo4, y_hi4)
    ax.set_title("E4: BUPT Held-Out Test + 60-Ep RL", pad=8)
    add_panel_label(ax, "b", x=-0.16, y=1.05)

    fig.subplots_adjust(left=0.145, right=0.985, top=0.85, bottom=0.15, wspace=0.33)
    export_figure(fig, "fig4_real_traces_e3_e4", multipanel=True)


# ---------------------------------------------------------------------------
# Figure 5: E5 Scalability (50->1000 UEs + P99 Speedup) & E6 Component Ablations
# ---------------------------------------------------------------------------
def build_fig5_e5_e6() -> None:
    df5 = pd.read_csv(RESULTS_DIR / "e5_results.csv")
    df6 = pd.read_csv(RESULTS_DIR / "e6_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(186 * MM, 70 * MM), gridspec_kw={"wspace": 0.36})

    # Panel a: E5 Scalability across 50->1000 UEs (Workload% left axis + P99 ms right axis)
    ax = axes[0]
    style_grid(ax, "y")
    scales = sorted(df5["users"].unique())
    cell_map = {50: 4, 200: 9, 500: 16, 1000: 25}
    x_s = np.arange(len(scales))

    opt_w, opt_w_ci, opt_p99 = [], [], []
    gnn_w, gnn_w_ci, gnn_p99, gnn_v = [], [], [], []
    for u in scales:
        so = df5[(df5["policy"] == "C-RPD-Opt") & (df5["users"] == u)]
        sg = df5[(df5["policy"] == "C-RPD-GNN") & (df5["users"] == u)]
        m, e = ci_mean_half(so["work_pct"].to_numpy(float))
        opt_w.append(m)
        opt_w_ci.append(e)
        opt_p99.append(float(so["step_time_p99_ms"].mean()))

        m2, e2 = ci_mean_half(sg["work_pct"].to_numpy(float))
        gnn_w.append(m2)
        gnn_w_ci.append(e2)
        gnn_p99.append(float(sg["step_time_p99_ms"].mean()))
        gnn_v.append(float(sg["battery_viol_pct"].mean()))

    l1 = ax.errorbar(
        x_s, opt_w, yerr=opt_w_ci, capsize=2.0, elinewidth=0.8,
        linestyle="-", linewidth=1.7, color=COLORS["C-RPD-Opt"],
        marker="o", markersize=7.8, markerfacecolor="white",
        markeredgecolor=COLORS["C-RPD-Opt"], markeredgewidth=1.6,
        label="Opt Work (%)", zorder=4,
    )
    l2 = ax.errorbar(
        x_s, gnn_w, yerr=gnn_w_ci, capsize=2.0, elinewidth=0.8,
        linestyle="--", linewidth=1.45, color=COLORS["C-RPD-GNN"],
        marker="s", markersize=4.5, markerfacecolor=COLORS["C-RPD-GNN"],
        markeredgecolor=INK, markeredgewidth=0.55,
        label="GNN Work (%)", zorder=5,
    )

    ax.set_xticks(x_s)
    ax.set_xticklabels([f"{u} UEs\n({cell_map.get(int(u), 0)}c)" for u in scales])
    ax.set_ylabel("Completed Workload (%)")
    ax.set_ylim(0.0, max(48.0, max(opt_w) * 1.25))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim(-0.3, 4.16)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(SPINE)
    ax2.spines["right"].set_linewidth(0.75)
    l3, = ax2.plot(
        x_s, opt_p99, linestyle=":", linewidth=1.25, color="#B45309",
        marker="^", markersize=4.8, markerfacecolor="white", markeredgecolor="#B45309",
        label="Opt P99 (ms)", zorder=3,
    )
    l4, = ax2.plot(
        x_s, gnn_p99, linestyle="-.", linewidth=1.35, color=CRIMSON,
        marker="v", markersize=4.8, markerfacecolor=CRIMSON, markeredgecolor=INK, markeredgewidth=0.45,
        label="GNN P99 (ms)", zorder=4,
    )
    ax2.set_ylabel("Single-Thread P99 Runtime (ms/slot)", color="#7C2D12", fontsize=7.0)
    ax2.tick_params(axis="y", colors="#7C2D12", labelsize=6.5)
    p99_top = float(np.ceil((max(opt_p99) * 1.48) / 50.0) * 50.0)
    ax2.set_ylim(-12.0, max(p99_top, 250.0))

    # Dynamic vertical dimension bracket cleanly to the right of 1000 UEs
    speedup_1000 = opt_p99[-1] / max(gnn_p99[-1], 1e-6)
    bx = x_s[-1] + 0.14
    ax2.plot([x_s[-1] + 0.04, bx], [opt_p99[-1], opt_p99[-1]], color=EMERALD, lw=0.7, ls=":", zorder=6)
    ax2.plot([x_s[-1] + 0.04, bx], [gnn_p99[-1], gnn_p99[-1]], color=EMERALD, lw=0.7, ls=":", zorder=6)
    ax2.annotate(
        "", xy=(bx, opt_p99[-1]), xytext=(bx, gnn_p99[-1]),
        arrowprops={"arrowstyle": "<->", "color": EMERALD, "lw": 0.85, "shrinkA": 1, "shrinkB": 1},
        zorder=7,
    )
    ax2.text(
        bx + 0.06, 0.5 * (opt_p99[-1] + gnn_p99[-1]),
        f"{speedup_1000:.1f}\u00d7 P99\nspeedup\n(BV {gnn_v[-1]:.1f}%)",
        fontsize=5.4, fontweight="bold", color=EMERALD, ha="left", va="center", zorder=7,
    )

    ax.set_title("E5: Zero-Shot Scale-Up & Runtime (50–1000 UEs)", pad=26)
    handles = [l1, l2, l3, l4]
    labels = [h.get_label() for h in handles]
    ax.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.48, 1.02),
        ncol=2, columnspacing=0.8, handletextpad=0.3, handlelength=1.2, fontsize=5.6,
    )
    add_panel_label(ax, "a", x=-0.16, y=1.18)

    # Panel b: E6 Component, Rate-Channel & Delayed-OCV Ablation
    ax = axes[1]
    style_grid(ax, "y")
    avail_ab = set(df6["ablation"].unique())
    cand_ab = [
        ("C-RPD-Opt", "Full DtACI", "#0F4D92"),
        ("C-RPD-BatOnly", "Bat-Only", "#2563EB"),
        ("C-RPD-NoPrecharge", "No Prechg.", "#6BAED6"),
        ("C-RPD-NoPowerOpt", "No Opt. Pwr", "#94A3B8"),
        ("C-RPD-RateDelayOnly", "Rate Delay", "#7C3AED"),
        ("C-RPD-DelayOnly", "Bat. Delay", "#D97706"),
        ("C-RPD-DelayedOCV", "Delayed OCV", "#B45309"),
        ("C-RPD-DelayedOCV-Adap", "OCV + Adap.", "#1B7A58"),
    ]
    sel_ab = [item for item in cand_ab if item[0] in avail_ab]
    ab_order = [x[0] for x in sel_ab]
    ab_labels = [x[1] for x in sel_ab]
    ab_colors = [x[2] for x in sel_ab]

    means, elo, ehi, viols = [], [], [], []
    for ab in ab_order:
        sub = df6[df6["ablation"] == ab]
        m, lo_e, hi_e = ci_mean_asym(sub["work_pct"].to_numpy(float))
        means.append(m)
        elo.append(lo_e)
        ehi.append(hi_e)
        viols.append(float(sub["battery_viol_pct"].mean()))

    x_a = np.arange(len(ab_order))
    bars = ax.bar(
        x_a, means, width=0.58, yerr=[elo, ehi], capsize=1.8,
        color=ab_colors, edgecolor=SPINE, linewidth=0.55,
        error_kw={"elinewidth": 0.85, "ecolor": SPINE, "capthick": 0.75}, zorder=3,
    )

    top_pts: list[float] = []
    for i, ab in enumerate(ab_order):
        pts = df6[df6["ablation"] == ab]["work_pct"].to_numpy(float)
        top_pts.append(float(np.max(pts)) if pts.size > 0 else means[i])
        jit = np.linspace(-0.08, 0.08, len(pts))
        ax.scatter(
            np.full_like(pts, x_a[i]) + jit, pts,
            s=7, facecolor="white", edgecolor=INK, linewidth=0.5, alpha=0.85, zorder=5,
        )

    y_top6 = float(np.ceil((max(max(m + h, tp) for m, h, tp in zip(means, ehi, top_pts)) * 1.38) / 4.0) * 4.0)
    for i, b in enumerate(bars):
        cx = b.get_x() + b.get_width() / 2
        lbl = f"{means[i]:.1f}%\n({viols[i]:.1f}%)"
        if i == 0:
            col, fw = SAPPHIRE, "bold"
        elif ab_order[i] == "C-RPD-DelayedOCV-Adap" or viols[i] <= 2.0:
            col, fw = EMERALD, "bold"
        elif viols[i] > 5.0:
            col, fw = CRIMSON, "bold"
        else:
            col, fw = INK, "normal"
        y_anchor = max(b.get_height() + ehi[i], top_pts[i]) + y_top6 * 0.032
        ax.text(
            cx, y_anchor,
            lbl, ha="center", va="bottom", fontsize=4.8, color=col, fontweight=fw,
        )

    ax.set_xticks(x_a)
    ax.set_xticklabels(ab_labels, fontsize=5.5, rotation=24, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Completed Workload (%)")
    ax.set_ylim(0, max(y_top6, 16.0))
    ax.set_title("E6: Work and Battery Violations", pad=26)
    add_panel_label(ax, "b", x=-0.16, y=1.18)

    fig.subplots_adjust(left=0.068, right=0.98, top=0.77, bottom=0.23, wspace=0.36)
    export_figure(fig, "fig5_e5_e6_scale_ablation", multipanel=True)


def build_fig_s1_learning_curves() -> None:
    """Supplementary Figure S1: 10-seed 60-episode E4 fixed-seed held-out validation curves."""
    curve_csv = RESULTS_DIR / "e4_learning_curves.csv"
    if not curve_csv.exists():
        print(f"Skipping Fig S1 (missing {curve_csv})")
        return
    dfc = pd.read_csv(curve_csv)
    use_val = "val_work_pct" in dfc.columns and dfc["val_work_pct"].notna().any()
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), gridspec_kw={"wspace": 0.25})
    pol_order = [p for p in ("C-RPD-GNN-Fast", "MAPPO-GAT-Safe", "MAPPO-GAT-Clip", "MAPPO-GAT", "LyDROO", "PPO-Lagrangian") if p in set(dfc["policy"])]
    styles = {
        "C-RPD-GNN-Fast": ("-", 1.9, "o"),
        "MAPPO-GAT-Safe": ("--", 1.6, "s"),
        "MAPPO-GAT-Clip": ((0, (1, 1)), 1.4, "p"),
        "MAPPO-GAT": (":", 1.5, "P"),
        "LyDROO": ("-.", 1.5, "D"),
        "PPO-Lagrangian": ((0, (3, 1, 1, 1)), 1.4, "v"),
    }
    work_col = "val_work_pct" if use_val else "work_pct"
    max_w_val = float(dfc[work_col].dropna().max()) if dfc[work_col].notna().any() else 26.0
    w_top = max(26.0, float(np.ceil((max_w_val * 1.12) / 10.0) * 10.0))
    cols = (
        ("val_work_pct", "Validation Workload (%)", "E4 Validation Workload (60 Episodes)", (0.0, w_top))
        if use_val else
        ("work_pct", "Episode Completed Workload (%)", "E4 Training Workload (60 Episodes, 10 Seeds)", (0.0, w_top))
    ), (
        ("val_bat_viol_pct", "Validation Battery Violations (%)", "E4 Validation Battery Violations (60 Episodes)", (-2.0, 114.0))
        if use_val else
        ("battery_viol_pct", "Episode Battery Violation Rate (%)", "E4 Training Physical Safety (60 Episodes, 10 Seeds)", (-2.0, 114.0))
    )

    for p_idx, (col_name, ylabel, title, ylim) in enumerate(cols):
        ax = axes[p_idx]
        style_grid(ax, "y")
        max_ep = 60
        for pol in pol_order:
            sub = dfc[(dfc["policy"] == pol) & dfc[col_name].notna()]
            eps = sorted(sub["episode"].unique())
            if eps:
                max_ep = max(max_ep, int(max(eps)))
            means, los, his = [], [], []
            for ep in eps:
                vals = sub[sub["episode"] == ep][col_name].to_numpy(float)
                m, elo, ehi = ci_mean_asym(vals)
                means.append(m)
                los.append(m - elo)
                his.append(m + ehi)
            ls, lw, mk = styles.get(pol, ("-", 1.5, "o"))
            ax.fill_between(eps, los, his, color=COLORS[pol], alpha=0.14, zorder=2)
            ax.plot(eps, means, color=COLORS[pol], linestyle=ls, linewidth=lw, marker=mk if use_val else None, markersize=2.6, label=pol, zorder=4)
        if p_idx == 1:
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.axhline(2.0, color=EMERALD, linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)
            axins = ax.inset_axes([0.16, 0.67, 0.80, 0.25])
            axins.set_facecolor("white")
            for zpol in ("C-RPD-GNN-Fast", "MAPPO-GAT-Safe"):
                if zpol not in pol_order:
                    continue
                zsub = dfc[(dfc["policy"] == zpol) & dfc[col_name].notna()]
                zeps = sorted(zsub["episode"].unique())
                zmeans, zlos, zhis = [], [], []
                for ep in zeps:
                    zvals = zsub[zsub["episode"] == ep][col_name].to_numpy(float)
                    zm, zelo, zehi = ci_mean_asym(zvals)
                    zmeans.append(zm)
                    zlos.append(zm - zelo)
                    zhis.append(zm + zehi)
                zls, zlw, zmk = styles[zpol]
                axins.fill_between(zeps, zlos, zhis, color=COLORS[zpol], alpha=0.14, zorder=2)
                axins.plot(zeps, zmeans, color=COLORS[zpol], linestyle=zls, linewidth=zlw * 0.9, marker=zmk if use_val else None, markersize=2.0, zorder=4)
            axins.axhline(2.0, color=EMERALD, linestyle="--", linewidth=0.75, alpha=0.85, zorder=1)
            axins.set_xlim(0, max_ep + 1)
            axins.set_xticks([0, 20, 40, 60])
            axins.set_ylim(0.0, 7.0)
            axins.set_yticks([0, 2, 4, 6])
            axins.tick_params(labelsize=5.0)
            axins.set_title("Battery violations (0–7%)", fontsize=5.2, pad=2)
        ax.set_xlabel("Training episode (validation every 5 episodes)" if use_val else "Training Episode (300 Slots / Episode)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, max_ep + 1)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=8)
        add_panel_label(ax, "a" if p_idx == 0 else "b", x=-0.14, y=1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99),
        ncol=min(len(pol_order), 6), frameon=False, columnspacing=0.65, handletextpad=0.3, fontsize=5.4,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.15, wspace=0.25)
    export_figure(fig, "fig_s1_learning_curves", multipanel=True)


def main() -> None:
    global FIG_DIR, RESULTS_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=FIG_DIR)
    args = parser.parse_args()
    FIG_DIR, RESULTS_DIR = args.out, args.results
    configure_mpl()
    build_fig1_architecture()
    build_fig2_e1_e2()
    build_fig3_dtaci_dynamics()
    build_fig4_real_traces()
    build_fig5_e5_e6()
    build_fig_s1_learning_curves()
    print(f"Generated publication + supplementary figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
