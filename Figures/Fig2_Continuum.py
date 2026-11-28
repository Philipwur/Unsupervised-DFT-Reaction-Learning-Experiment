"""Figure 2: the carbon environments are a continuum, and what the two clustering methods do with it.

(a) Carbon environments on the first two principal components, marked by their bond-rule label.
(b) The same points marked by the number of oxygen neighbours.
(c) Share of environments that HDBSCAN leaves unassigned, one symbol per setting tried,
    spread sideways so they do not overlap.
(d) Gain in held-out log-likelihood of the Gaussian mixture against the number of states,
    with the number chosen for each element (95% of the gain).

The points in (a) and (b) are 12 000 of the 94 037 carbon environments, drawn at random over
all temperatures. The labels were added after the fit and played no part in it.

Reads  Data/CarbonPcaSample.csv, Data/KSelection_ZrC.json, ../Graveyard/20260828_HdbscanSweep.csv
Writes Fig2_Continuum.pdf and Fig2_Continuum.png next to this script
Run:   python Fig2_Continuum.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

Here = Path(__file__).resolve().parent
C_LATTICE, C_CHAIN, C_DISPLACED = fs.PALE, fs.GREEN, fs.PURPLE
C_NO_O, C_ONE_O, C_TWO_O = fs.PALE, fs.ORANGE, fs.INK

Elements = ["C", "O", "Zr"]
ElementNames = {"C": "Carbon", "O": "Oxygen", "Zr": "Zirconium"}
LineStyles = {"C": "-", "O": "--", "Zr": ":"}


def Scatter(Ax, Sample, Groups, LegendTitle):
    """Groups: (mask, label, colour, marker shape, filled, size)."""
    for Mask, Label, Colour, Shape, Filled, Size in Groups:
        Part = Sample[Mask]
        Ax.plot(Part.PC1, Part.PC2, ls="none", markersize=Size, markeredgewidth=0.45, rasterized=True,
                **fs.marker(Colour, Shape, Filled))
        Share = 100 * len(Part) / len(Sample)
        Ax.plot([], [], ls="none", markersize=4.2, markeredgewidth=0.9, label=f"{Label} ({Share:.0f}%)",
                **fs.marker(Colour, Shape, Filled))
    Ax.set_xlim(-0.33, 0.95)
    Ax.set_ylim(-0.33, 0.88)
    Ax.set_xticks([-0.2, 0.2, 0.6])
    Ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    Ax.set_xlabel("Principal component 1 (63%)")
    fs.legend(Ax, loc="upper left", title=LegendTitle, title_fontsize=8.5, alignment="left")


def PanelRuleLabels(Ax, Sample):
    Scatter(Ax, Sample, [(Sample.RuleLabel == "Lattice", "Lattice", C_LATTICE, "o", True, 1.3),
                         (Sample.RuleLabel == "Chain", "Chain", C_CHAIN, "o", True, 1.3),
                         (Sample.RuleLabel == "Displaced", "Displaced", C_DISPLACED, "^", False, 2.6)],
            "Bond-rule label")
    Ax.set_ylabel("Principal component 2 (13%)")


def PanelOxygen(Ax, Sample):
    Scatter(Ax, Sample, [(Sample.NO == 0, "None", C_NO_O, "o", True, 1.3),
                         (Sample.NO == 1, "One", C_ONE_O, "o", True, 1.3),
                         (Sample.NO >= 2, "Two or more", C_TWO_O, "^", False, 2.6)],
            "Oxygen neighbours")
    Ax.set_yticklabels([])


def PanelHdbscan(Ax, Hdb):
    for K, Element in enumerate(Elements):
        Noise = np.sort(Hdb.loc[Hdb.Element == Element, "Noise"].to_numpy()) * 100
        Shift = np.linspace(-0.2, 0.2, len(Noise))
        Ax.plot(K + Shift, Noise, ls="none", **fs.marker(fs.INK, "o", filled=False))
        print(f"  HDBSCAN unassigned, {ElementNames[Element]}: {Noise.min():.0f} to {Noise.max():.0f}%")
    Ax.set_xticks(range(len(Elements)))
    Ax.set_xticklabels([ElementNames[E] for E in Elements])
    Ax.set_xlim(-0.5, 2.5)
    Ax.set_ylim(0, 100)
    Ax.set_yticks([0, 25, 50, 75, 100])
    Ax.set_ylabel("Unassigned by HDBSCAN (%)")


def PanelMixtureSize(Ax, Selection):
    Ax.axhline(95, color=fs.RULE, lw=0.9, zorder=1)
    for Element in Elements:
        Curve = pd.DataFrame(Selection[Element]["Curve"])
        Gain = 100 * (Curve.HeldOutLL - Curve.HeldOutLL.iloc[0]) / (Curve.HeldOutLL.iloc[-1] - Curve.HeldOutLL.iloc[0])
        Chosen = int(Selection[Element]["KStar"])
        Ax.plot(Curve.K, Gain, color=fs.INK, ls=LineStyles[Element], label=f"{ElementNames[Element]} ({Chosen})")
        Ax.plot([Chosen], [float(Gain[Curve.K == Chosen].iloc[0])], ls="none", zorder=4, markersize=4.2,
                **fs.marker(fs.INK, "o"))
        print(f"  mixture states chosen, {ElementNames[Element]}: {Chosen}")
    Ax.set_xlim(1, 25)
    Ax.set_xticks([5, 10, 15, 20, 25])
    Ax.set_ylim(0, 106)
    Ax.set_yticks([0, 25, 50, 75, 100])
    Ax.set_xlabel("Mixture states")
    Ax.set_ylabel("Held-out likelihood gain (%)")
    fs.legend(Ax, loc="lower right", handlelength=2.2)


def Main():
    Sample = pd.read_csv(Here / "Data" / "CarbonPcaSample.csv")
    Hdb = pd.read_csv(Here.parent / "Graveyard" / "20260828_HdbscanSweep.csv")
    Selection = json.loads((Here / "Data" / "KSelection_ZrC.json").read_text())["Selection"]

    fs.style()
    Fig, Axes = fs.figure(fs.TEXT_WIDTH_MM, 122, nrows=2, ncols=2, gridspec_kw={"height_ratios": [1.3, 1]})
    (A, B), (C, D) = Axes
    PanelRuleLabels(A, Sample)
    PanelOxygen(B, Sample)
    PanelHdbscan(C, Hdb)
    PanelMixtureSize(D, Selection)
    fs.letters((A, B, C, D))
    Fig.tight_layout(pad=0.4, w_pad=1.4, h_pad=1.2)
    fs.save(Fig, Here / "Fig2_Continuum")


if __name__ == "__main__":
    Main()
