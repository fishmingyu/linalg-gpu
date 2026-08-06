#!/usr/bin/env python3
"""Render the verified eigh Full13 optimization timeline with seaborn."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "assets"


MILESTONES = [
    {
        "checkpoint": "PyTorch\nbaseline",
        "geomean_ms": 48.1703,
        "phase": "Mathematical restructuring",
        "improvement": "System solver +\nframework DAG",
    },
    {
        "checkpoint": "Routed\nprototype",
        "geomean_ms": 36.5921,
        "phase": "Mathematical restructuring",
        "improvement": "Structure-aware routes +\ntensor spectral divide",
    },
    {
        "checkpoint": "Robust\nsub-25",
        "geomean_ms": 24.8654,
        "phase": "Mathematical restructuring",
        "improvement": "Owned small solvers +\nguarded specialists",
    },
    {
        "checkpoint": "E074",
        "geomean_ms": (19.4732 + 19.5092) / 2,
        "phase": "Mathematical restructuring",
        "improvement": "Packed Householder,\nJacobi, exact leaves",
    },
    {
        "checkpoint": "E098",
        "geomean_ms": (17.3927 + 17.3759) / 2,
        "phase": "Owned exact/core",
        "improvement": "Owned n512 exact core +\noccupancy repair",
    },
    {
        "checkpoint": "E163",
        "geomean_ms": 14.9516,
        "phase": "Owned exact/core",
        "improvement": "Shared fixed-shape assets +\nroute co-design",
    },
    {
        "checkpoint": "E205",
        "geomean_ms": (11.897531 + 11.849357) / 2,
        "phase": "Owned exact/core",
        "improvement": "Triangle-only updates,\nblocked leaves, TF32 Newton",
    },
    {
        "checkpoint": "E549",
        "geomean_ms": (9.8612 + 9.8615) / 2,
        "phase": "Whole-parent DAG",
        "improvement": "Owned mixed1024\nB32 exact remainder",
    },
    {
        "checkpoint": "E634",
        "geomean_ms": 9.710156,
        "phase": "Whole-parent DAG",
        "improvement": "Split tridiagonal solve +\nH64 operator reuse",
    },
    {
        "checkpoint": "E813\nera",
        "geomean_ms": 9.034876,
        "phase": "Whole-parent DAG",
        "improvement": "Route-local completion +\ncorrection scheduling",
    },
    {
        "checkpoint": "E906",
        "geomean_ms": (8.6115 + 8.5743) / 2,
        "phase": "Blackwell execution",
        "improvement": "Cast-free FP16 split /\nFP32 sparse-WY replay",
    },
    {
        "checkpoint": "E1025",
        "geomean_ms": (8.289366 + 8.231114) / 2,
        "phase": "Blackwell execution",
        "improvement": "Default-queue PDL for\nthree split leaves",
    },
    {
        "checkpoint": "E1129",
        "geomean_ms": (7.984892 + 7.999579) / 2,
        "phase": "Blackwell execution",
        "improvement": "Precision-scheduled POTRF +\nshared DAG cleanup",
    },
    {
        "checkpoint": "E1216",
        "geomean_ms": (7.853697 + 7.908033) / 2,
        "phase": "Blackwell execution",
        "improvement": "Lower-authoritative B32 +\nrace-safe publication",
    },
    {
        "checkpoint": "E1383",
        "geomean_ms": 7.696652,
        "phase": "Frontier engineering",
        "improvement": "Adaptive correction +\ncompressed guards",
    },
    {
        "checkpoint": "E1549",
        "geomean_ms": 7.628997,
        "phase": "Frontier engineering",
        "improvement": "Reuse leaf eigenvalues;\nretain required CQR",
    },
    {
        "checkpoint": "E1592",
        "geomean_ms": (7.549397 + 7.585777) / 2,
        "phase": "Frontier engineering",
        "improvement": "Remove identity / projector\nmaterialization",
    },
    {
        "checkpoint": "E1632",
        "geomean_ms": (7.471881 + 7.494944) / 2,
        "phase": "Frontier engineering",
        "improvement": "Device-only n176 guard +\nprofitable square gathers",
    },
]


PHASE_ORDER = [
    "Mathematical restructuring",
    "Owned exact/core",
    "Whole-parent DAG",
    "Blackwell execution",
    "Frontier engineering",
]


PALETTE = {
    "Mathematical restructuring": "#3366CC",
    "Owned exact/core": "#7B61A8",
    "Whole-parent DAG": "#D17A22",
    "Blackwell execution": "#168C80",
    "Frontier engineering": "#C4455D",
}


def _tick_ms(value: float, _position: int) -> str:
    if value < 10:
        return f"{value:.1f}"
    return f"{value:g}"


def render() -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(MILESTONES)
    frame["order"] = range(len(frame))

    sns.set_theme(
        context="talk",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "axes.edgecolor": "#344054",
            "axes.labelcolor": "#344054",
            "text.color": "#1D2939",
            "xtick.color": "#475467",
            "ytick.color": "#475467",
            "grid.color": "#D0D5DD",
            "grid.linewidth": 0.8,
        },
    )

    fig, ax = plt.subplots(figsize=(24, 12), constrained_layout=False)
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#FAFBFC")

    phase_ranges = {
        phase: (
            frame.loc[frame["phase"] == phase, "order"].min(),
            frame.loc[frame["phase"] == phase, "order"].max(),
        )
        for phase in PHASE_ORDER
    }
    for phase, (left, right) in phase_ranges.items():
        ax.axvspan(
            left - 0.48,
            right + 0.48,
            color=PALETTE[phase],
            alpha=0.065,
            linewidth=0,
            zorder=0,
        )

    sns.lineplot(
        data=frame,
        x="order",
        y="geomean_ms",
        color="#344054",
        linewidth=3.0,
        marker=None,
        sort=False,
        ax=ax,
        zorder=2,
    )
    sns.scatterplot(
        data=frame,
        x="order",
        y="geomean_ms",
        hue="phase",
        hue_order=PHASE_ORDER,
        palette=PALETTE,
        s=210,
        edgecolor="white",
        linewidth=2.2,
        ax=ax,
        zorder=4,
    )

    annotation_offsets = [
        48,
        -58,
        48,
        -58,
        48,
        -58,
        48,
        -62,
        52,
        -62,
        56,
        -66,
        58,
        -70,
        64,
        -72,
        68,
        -76,
    ]
    for row, offset in zip(frame.itertuples(index=False), annotation_offsets):
        vertical_alignment = "bottom" if offset > 0 else "top"
        ax.annotate(
            f"{row.geomean_ms:.2f} ms\n{row.improvement}",
            xy=(row.order, row.geomean_ms),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=8.7,
            linespacing=1.17,
            bbox={
                "boxstyle": "round,pad=0.42",
                "facecolor": "white",
                "edgecolor": PALETTE[row.phase],
                "linewidth": 1.1,
                "alpha": 0.96,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": PALETTE[row.phase],
                "linewidth": 1.0,
                "alpha": 0.85,
            },
            zorder=5,
        )

    ax.set_yscale("log")
    ax.set_ylim(5.65, 67.0)
    ticks = [6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(_tick_ms))
    ax.grid(axis="y", which="major", alpha=0.72)
    ax.grid(axis="x", visible=False)

    ax.set_xlim(-0.65, len(frame) - 0.25)
    ax.set_xticks(frame["order"])
    ax.set_xticklabels(frame["checkpoint"], fontsize=9.3, fontweight="semibold")
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("Optimization checkpoint", labelpad=18, fontsize=13)
    ax.set_ylabel("Official Full13 geometric mean (ms, log scale)", fontsize=13)

    ax.set_title(
        "Batched eigh Kernel Optimization Evolution",
        loc="left",
        fontsize=25,
        fontweight="bold",
        pad=56,
        color="#101828",
    )
    ax.text(
        0.0,
        1.035,
        "NVIDIA GB200 / SM100  |  lower is better  |  node labels show the main promoted change",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        color="#667085",
    )
    ax.text(
        1.0,
        1.035,
        "20-ms checkpoint -> E1632: 2.61x  (-61.6%)     |     PyTorch -> E1632: 6.44x",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color="#344054",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#F2F4F7",
            "edgecolor": "#D0D5DD",
        },
    )

    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles,
        labels,
        title="Optimization regime",
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.115),
        frameon=False,
        fontsize=10,
        title_fontsize=10,
        handletextpad=0.4,
        columnspacing=1.35,
    )
    for handle in legend.legend_handles:
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([90])
        elif hasattr(handle, "set_markersize"):
            handle.set_markersize(7)

    sns.despine(ax=ax, top=True, right=True)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.82, bottom=0.20)

    png_path = OUTPUT_DIR / "eigh_evolution_20ms_to_7p48.png"
    svg_path = OUTPUT_DIR / "eigh_evolution_20ms_to_7p48.svg"
    fig.savefig(png_path, dpi=220, facecolor=fig.get_facecolor())
    fig.savefig(svg_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_path, svg_path


if __name__ == "__main__":
    png, svg = render()
    print(png.relative_to(ROOT))
    print(svg.relative_to(ROOT))
