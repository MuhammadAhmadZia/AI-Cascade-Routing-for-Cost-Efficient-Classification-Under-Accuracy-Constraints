"""All four manuscript figures, drawn with matplotlib in one style.

Run from the repository root:
    python src/paper_figures.py [output_folder]

Figures 1 and 2 are method schematics; panels (c) and (d) of Figure 2 are
illustrative shapes, not measured data. Figures 3 and 4 are drawn from
results/summary_full.csv (95% retention floor, frontier operating points).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

INK = "#1f2933"
GREY = "#8a949e"
LIGHT = "#e9edf1"
ACCENT = "#c0504d"   # offload path

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "text.color": INK,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
}


def _box(ax, x, y, w, h, text="", fc="white", ec=INK, lw=0.8, ls="-", fs=8, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=z + 1)


def _arrow(ax, p, q, color=INK, ls="-", lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=4))


def figure1(out: Path) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.6, 2.55))
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.2); ax.axis("off")

    # tier frames
    _box(ax, 0.15, 0.15, 4.9, 6.75, fc="none", ec=GREY, lw=0.6, ls=(0, (3, 2)), z=1)
    ax.text(0.3, 6.62, "device", fontsize=7, color=GREY, va="center")
    _box(ax, 6.35, 0.15, 3.5, 3.25, fc="none", ec=GREY, lw=0.6, ls=(0, (3, 2)), z=1)
    ax.text(6.5, 3.12, "server", fontsize=7, color=GREY, va="center")

    # local path
    _box(ax, 1.25, 5.55, 2.7, 0.8, r"item $x$")
    _box(ax, 1.25, 4.15, 2.7, 0.8, r"$M_s$", fc=LIGHT)
    _box(ax, 1.25, 2.75, 2.7, 0.8, r"$s(x)$")
    for y0, y1 in [(5.55, 4.95), (4.15, 3.55), (2.75, 2.2)]:
        _arrow(ax, (2.6, y0), (2.6, y1))

    # decision diamond
    cx, cy, dx, dy = 2.6, 1.65, 1.25, 0.55
    ax.add_patch(Polygon([(cx - dx, cy), (cx, cy + dy), (cx + dx, cy), (cx, cy - dy)],
                         closed=True, fc="white", ec=INK, lw=0.8, zorder=2))
    ax.text(cx, cy, r"$s(x)<\tau^{*}$", ha="center", va="center", fontsize=8, zorder=3)

    # keep local answer
    _box(ax, 0.45, 0.35, 1.3, 0.65, r"$\hat{y}_s$", fc=LIGHT)
    ax.plot([cx - dx, 1.1], [cy, cy], color=INK, lw=0.8, zorder=3)
    _arrow(ax, (1.1, cy), (1.1, 1.0))
    ax.text(1.05, cy + 0.12, "no", fontsize=7, ha="right", va="bottom")

    # offload
    _arrow(ax, (cx + dx, cy), (6.75, cy), color=ACCENT, ls=(0, (3, 2)), lw=0.9)
    ax.text(5.7, cy + 0.12, "yes", fontsize=7, ha="center", va="bottom", color=ACCENT)
    _box(ax, 6.75, 1.25, 2.7, 0.8, r"$M_\ell$", fc=LIGHT)
    _box(ax, 7.45, 0.35, 1.3, 0.6, r"$\hat{y}_\ell$", fc=LIGHT)
    _arrow(ax, (8.1, 1.25), (8.1, 0.95))

    # offline threshold
    ax.text(7.45, 5.0, r"$\tau^{*}$: fewest offloads" "\n" r"with $A(\tau)\geq t\,a_\ell$",
            fontsize=7, ha="center", va="center", color=GREY)
    ax.add_patch(FancyArrowPatch((6.3, 4.65), (cx + 0.55, cy + 0.42), arrowstyle="-|>",
                                 mutation_scale=6, color=GREY, lw=0.6, ls=(0, (1, 1.5)),
                                 connectionstyle="arc3,rad=0.25", zorder=4))
    fig.savefig(out / "figure1_concept.pdf"); fig.savefig(out / "figure1_concept.png")
    return fig


def figure2(out: Path) -> plt.Figure:
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 1.6),
                            gridspec_kw={"width_ratios": [1.05, 1.15, 0.9, 0.95], "wspace": 0.35})
    for ax, letter in zip(axs, "abcd"):
        ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)

    # (a) prompt as a token strip: instruction | x | label list
    ax = axs[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    segs = [(0.2, 1.8, LIGHT, r"$I$"), (2.0, 4.8, "white", r"$x$"), (6.8, 3.0, LIGHT, r"$y_{1:K}$")]
    for x0, w, fc, lab in segs:
        _box(ax, x0, 2.6, w, 1.1, fc=fc)
        ax.text(x0 + w / 2, 3.15, lab, ha="center", va="center", fontsize=7)
    ax.annotate("", xy=(0.2, 4.15), xytext=(9.8, 4.15),
                arrowprops=dict(arrowstyle="|-|", lw=0.6, color=INK, mutation_scale=2.5))
    ax.text(5.0, 4.45, r"prefix $P(x)$", ha="center", va="bottom", fontsize=7)

    # (b) one cached prefix, K label continuations
    ax = axs[1]; ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    _box(ax, 0.2, 2.45, 4.0, 1.1, "KV", fc=LIGHT, fs=7)
    ys = [4.7, 3.0, 0.9]
    for y, lab in zip(ys, [r"$y_1$", r"$y_2$", r"$y_K$"]):
        ax.plot([4.2, 5.0, 5.0], [3.0, 3.0, y + 0.35], color=INK, lw=0.6)
        _arrow(ax, (5.0, y + 0.35), (5.6, y + 0.35))
        _box(ax, 5.6, y, 1.6, 0.7, lab, fs=7)
        ax.text(7.45, y + 0.35, r"$\log p$", fontsize=7, va="center")
    ax.text(6.4, 2.1, r"$\vdots$", ha="center", va="center", fontsize=8)

    # (c) sorted label probabilities (illustrative)
    ax = axs[2]
    p = np.array([0.46, 0.21, 0.11, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01])
    ax.bar(np.arange(len(p)), p, width=0.75, color=[INK] + [GREY] * (len(p) - 1))
    ax.annotate("", xy=(1.55, p[1]), xytext=(1.55, p[0]),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=ACCENT, mutation_scale=5))
    ax.text(1.85, (p[0] + p[1]) / 2, "margin", fontsize=7, color=ACCENT, va="center")
    ax.text(0.45, p[0] + 0.02, r"$p_{(1)}$", fontsize=7, ha="left", va="bottom")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_ylim(0, 0.6)
    ax.set_xlabel("labels, sorted", fontsize=7, labelpad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (d) accuracy against cost (illustrative shapes)
    ax = axs[3]
    c = np.linspace(0, 1, 200)
    gate = 0.55 + 0.4 * (1 - (1 - c) ** 3)
    rand = 0.55 + 0.4 * c
    floor = 0.93
    ax.plot(c, rand, color=GREY, lw=0.8)
    ax.plot(c, gate, color=INK, lw=1.2)
    ax.axhline(floor, color=ACCENT, lw=0.7, ls=(0, (3, 2)))
    i = np.argmax(gate >= floor)
    ax.plot(c[i], gate[i], "o", ms=3.5, color=INK, zorder=5)
    ax.text(0.02, floor + 0.015, r"$t\,a_\ell$", fontsize=7, color=ACCENT, ha="left", va="bottom")
    ax.text(0.62, 0.72, "random", fontsize=7, color=GREY, ha="left")
    ax.set_xticks([c[i]]); ax.set_xticklabels([r"$\tau^{*}$"], fontsize=7)
    ax.set_yticks([]); ax.set_xlim(0, 1.0); ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("cost", fontsize=7, labelpad=1, loc="right"); ax.set_ylabel("accuracy", fontsize=7, labelpad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # flow arrows between panels
    for a, b in zip(axs[:-1], axs[1:]):
        x0 = a.get_position().x1 + 0.004; x1 = b.get_position().x0 - 0.004
        fig.add_artist(FancyArrowPatch((x0, 0.5), (x1, 0.5), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=7, color=GREY, lw=0.7))
    fig.savefig(out / "figure2_pipeline.pdf"); fig.savefig(out / "figure2_pipeline.png")
    return fig


DATASETS = [("cfpb", "CFPB"), ("banking77", "Banking77"), ("ledgar", "LEDGAR"), ("clinc150", "CLINC150")]
SMALL = ("qwen3-1.7b", "qwen3-4b")


def _open_axes(ax, labelsize=7):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=labelsize, length=2, pad=1.5)


def _pairs(ax, S, field, pct=True, label_vals=False, fmt="{:.1f}", dodge=0.0, fs=7):
    """One dataset per x slot: 1.7B open circle, 4B filled circle, joined."""
    for i, (ds, _) in enumerate(DATASETS):
        a = S[(S.dataset == ds) & (S.small == SMALL[0])][field].iloc[0]
        b = S[(S.dataset == ds) & (S.small == SMALL[1])][field].iloc[0]
        ax.plot([i - dodge, i + dodge], [a, b], color=GREY, lw=1.0, zorder=1)
        ax.plot(i - dodge, a, "o", ms=4.5, mfc="white", mec=INK, mew=0.9, zorder=3)
        ax.plot(i + dodge, b, "o", ms=4.5, mfc=INK, mec=INK, zorder=3)
        if label_vals:
            ax.text(i + dodge + 0.14, a, fmt.format(100 * a), fontsize=fs, va="center", ha="left", color=GREY)
            ax.text(i + dodge + 0.14, b, fmt.format(100 * b), fontsize=fs, va="center", ha="left", color=INK)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([d[1] for d in DATASETS], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.4, len(DATASETS) - 0.35)
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _open_axes(ax, labelsize=fs + 0.5)


def figure3(out: Path, summary: Path) -> plt.Figure:
    # drawn at the full page width it is printed at (about 6.9 in), so the type is printed at its own size
    S = pd.read_csv(summary)
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.42, "width_ratios": [0.9, 0.9, 1.25]})
    fl, ft = 8, 8.5
    _pairs(axs[0], S, "auroc", pct=False, dodge=0.13, fs=7.5)
    axs[0].set_ylim(0.5, 1.0); axs[0].set_ylabel("error-detection AUROC", fontsize=fl)
    axs[0].set_title("(a) detection quality", loc="left", fontsize=ft)
    _pairs(axs[1], S, "esc_at_95", fs=7.5)
    axs[1].set_ylim(0, 1.0); axs[1].set_ylabel("offload rate", fontsize=fl)
    axs[1].set_title("(b) items offloaded", loc="left", fontsize=ft)
    _pairs(axs[2], S, "save_at_95", label_vals=True, fs=7.5)
    axs[2].set_ylim(0, 0.85); axs[2].set_ylabel("estimated compute saving (%)", fontsize=fl)
    axs[2].set_title("(c) estimated compute saved", loc="left", fontsize=ft)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="local Qwen3-1.7B"),
                        Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5, label="local Qwen3-4B")],
               loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=fl,
               handletextpad=0.3, columnspacing=1.5)
    fig.savefig(out / "figure3_retention.pdf"); fig.savefig(out / "figure3_retention.png")
    return fig


def figure4(out: Path, summary: Path) -> plt.Figure:
    S = pd.read_csv(summary)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x, y = S.small_acc.values, S.save_at_95.values
    b, a = np.polyfit(x, y, 1); r = np.corrcoef(x, y)[0, 1]
    xs = np.linspace(0.25, 0.75, 50)
    ax.plot(xs, a + b * xs, color=ACCENT, lw=0.8, ls=(0, (3, 2)), zorder=1)
    offsets = {"cfpb": (0.012, -0.045), "banking77": (-0.012, 0.035), "ledgar": (-0.012, 0.035),
               "clinc150": (-0.012, 0.035)}
    for ds, name in DATASETS:
        sub = S[S.dataset == ds].set_index("small")
        p0, p1 = sub.loc[SMALL[0]], sub.loc[SMALL[1]]
        ax.plot([p0.small_acc, p1.small_acc], [p0.save_at_95, p1.save_at_95], color=GREY, lw=0.9, zorder=2)
        ax.plot(p0.small_acc, p0.save_at_95, "o", ms=4.5, mfc="white", mec=INK, mew=0.9, zorder=3)
        ax.plot(p1.small_acc, p1.save_at_95, "o", ms=4.5, mfc=INK, mec=INK, zorder=3)
        dx, dy = offsets[ds]
        ax.text(p1.small_acc + dx, p1.save_at_95 + dy, name, fontsize=7,
                ha="left" if dx > 0 else "right", va="center")
    ax.text(0.745, 0.06, f"Pearson $r$ = {r:.2f}, 8 pairs", fontsize=7, color=ACCENT, ha="right")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.5, label="local Qwen3-1.7B"),
                       Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=4.5, label="local Qwen3-4B")],
              loc="upper left", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    ax.set_xlim(0.25, 0.75); ax.set_ylim(0, 0.82)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("local-model accuracy", fontsize=7)
    ax.set_ylabel("estimated saving at 95% retention", fontsize=7)
    _open_axes(ax)
    fig.savefig(out / "figure4_scaling.pdf"); fig.savefig(out / "figure4_scaling.png")
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    figure1(out); figure2(out)
    summary = Path("results/summary_full.csv")
    figure3(out, summary); figure4(out, summary)
