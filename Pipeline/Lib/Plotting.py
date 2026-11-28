"""Shared plotting conventions (matplotlib, static PNG/PDF).

Palette follows the validated default of the dataviz reference (light mode):
three categorical slots that pass all-pairs CVD checks, one sequential hue, and
recessive chrome. More than three classes on one axis -> facet, do not add hues.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

Surface = "#fcfcfb"
InkPrimary = "#0b0b0b"
InkSecondary = "#52514e"
InkMuted = "#898781"
Gridline = "#e1e0d9"
Baseline = "#c3c2b7"
Series = ["#2a78d6", "#eb6834", "#1baf7a"]      # blue, orange, aqua (all-pairs safe)
Neutral = "#c8c7c1"                              # background points in facets
SequentialBlue = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]

plt.rcParams.update({
    "figure.facecolor": Surface, "axes.facecolor": Surface, "savefig.facecolor": Surface,
    "axes.edgecolor": Baseline, "axes.labelcolor": InkSecondary, "axes.titlecolor": InkPrimary,
    "xtick.color": InkMuted, "ytick.color": InkMuted, "grid.color": Gridline,
    "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
    "lines.linewidth": 2.0, "lines.markersize": 5,
})


def SavePng(Fig, Path, Dpi=150):
    os.makedirs(os.path.dirname(Path), exist_ok=True)
    Fig.savefig(Path, dpi=Dpi, bbox_inches="tight")
    plt.close(Fig)


def FacetScatter(XY, Labels, Title, Path, MaxPoints=20000, Seed=0, AxisNames=("PC1", "PC2")):
    """One panel per label: every point in neutral grey, the label's points in blue.

    XY : (N, 2) array, Labels : (N,) str array. Subsamples to MaxPoints for speed.
    """
    Rng = np.random.default_rng(Seed)
    if len(XY) > MaxPoints:
        Pick = Rng.choice(len(XY), MaxPoints, replace=False)
        XY, Labels = XY[Pick], Labels[Pick]
    Names, Counts = np.unique(Labels, return_counts=True)
    Order = np.argsort(-Counts)
    Names, Counts = Names[Order], Counts[Order]
    NPanels = len(Names)
    NCols = min(3, NPanels)
    NRows = int(np.ceil(NPanels / NCols))
    Fig, Axes = plt.subplots(NRows, NCols, figsize=(3.6 * NCols, 3.2 * NRows), squeeze=False)
    for K, Ax in enumerate(Axes.ravel()):
        if K >= NPanels:
            Ax.axis("off")
            continue
        Mask = Labels == Names[K]
        Ax.scatter(XY[:, 0], XY[:, 1], s=2, c=Neutral, linewidths=0, rasterized=True)
        Ax.scatter(XY[Mask, 0], XY[Mask, 1], s=3, c=Series[0], linewidths=0, rasterized=True)
        Ax.set_title(f"{Names[K]}  (n = {Counts[K]})", loc="left")
        Ax.set_xlabel(AxisNames[0])
        Ax.set_ylabel(AxisNames[1])
    Fig.suptitle(Title, x=0.01, ha="left", color=InkPrimary, fontsize=11)
    Fig.tight_layout()
    SavePng(Fig, Path)


def ScreePlot(ExplainedRatio, Title, Path, Marks=(0.90, 0.95, 0.99)):
    Cum = np.cumsum(ExplainedRatio)
    Fig, Ax = plt.subplots(figsize=(5, 3.2))
    Ax.plot(np.arange(1, len(Cum) + 1), Cum, color=Series[0], marker="o", markersize=3)
    for M in Marks:
        K = int(np.searchsorted(Cum, M) + 1)
        Ax.axhline(M, color=Gridline, linewidth=0.8)
        Ax.annotate(f"{int(M * 100)} % at {K}", xy=(K, M), xytext=(K + 1, M - 0.05),
                    color=InkSecondary, fontsize=8)
    Ax.set_xlabel("components")
    Ax.set_ylabel("cumulative explained variance")
    Ax.set_ylim(0, 1.02)
    Ax.set_title(Title, loc="left")
    Fig.tight_layout()
    SavePng(Fig, Path)
