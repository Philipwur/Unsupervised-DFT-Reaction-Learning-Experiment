"""Draw the four figures of the README from the small data files in Figures/Data/.

    python MakeFigures.py

Each figure is written as PNG (300 dpi) and PDF (vector) next to this script.
Nothing here needs the trajectories or the Cache/ folder.

Data files and where they come from:
    DescriptorSweep_*.csv, ReductionSweep_*.csv   written by Pipeline/SweepDescriptor.py and SweepReduction.py
    KSelection_ZrC.json                           written by Pipeline/Stage3_Cluster.py --tag ZrC
    CarbonPcaSample.csv                           12 000 carbon environments drawn at random (seed 20260715)
                                                  from the Stage-2 scores of the ZrC-only PCA
    KillTest3_Auc.csv                             mean AUC printed by KillTests/Test3_FatePrediction.py
    ../Graveyard/20260828_HdbscanSweep.csv        written by Graveyard/20260828_HdbscanSweep.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Here = os.path.dirname(os.path.abspath(__file__))
DataDir = os.path.join(Here, "Data")

# Three categorical hues that stay distinguishable under colour-vision deficiency,
# plus inks for text and neutral marks.
Blue, Orange, Aqua = "#2a78d6", "#eb6834", "#1baf7a"
Ink, InkSoft, InkMuted, Rule = "#0b0b0b", "#52514e", "#8a8983", "#dddcd6"

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": 8,
    "axes.labelcolor": InkSoft,
    "axes.edgecolor": InkMuted,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": InkSoft,
    "ytick.color": InkSoft,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

Temperatures = [873, 973, 1073, 1273]
Paper1Chain = [35, 31, 48, 69]          # chain carbons at 140 ps, counted with bond rules
ReferenceName = "reference (PerComp, K95)"

VariantNames = {
    "r4.0": "SOAP cutoff 4.0 Å",
    "r5.0": "SOAP cutoff 5.0 Å",
    "r6.5": "SOAP cutoff 6.5 Å",
    "s0.35": "SOAP width 0.35 Å",
    ReferenceName: "reference settings",
    "Pca90": "PCA keeps 90 % variance",
    "Pca99": "PCA keeps 99 % variance",
    "SeedA": "other random seed (A)",
    "SeedB": "other random seed (B)",
}

StateNames = {
    "Lattice": "lattice C",
    "Lattice_O1": "lattice C–O",
    "Lattice_O2": "lattice C(–O)₂",
    "Chain": "chain C",
    "Chain_O1": "chain C–O",
    "Chain_O2": "chain C(–O)₂",
    "Removed": "removed as CO/CO₂",
    "O2_gas": "O₂ gas",
    "O2_ads": "O₂ adsorbed",
    "O_onC": "O on carbon",
    "O_scale": "O in the oxide",
}

ElementNames = {"C": "carbon", "O": "oxygen", "Zr": "zirconium"}


def PanelTitle(Ax, Letter, Title, X=0.0):
    """Bold panel letter and title on one line, starting at axes-fraction X (negative = left of the axis)."""
    Ax.text(X, 1.045, Letter, transform=Ax.transAxes, fontsize=10, fontweight="bold", color=Ink, va="bottom")
    Ax.text(X + 0.075 * 2.6 / Ax.get_position().width / Ax.figure.get_figwidth(), 1.05, Title,
            transform=Ax.transAxes, fontsize=8.5, fontweight="bold", color=Ink, va="bottom")


def Save(Fig, Name):
    for Ext in ("png", "pdf"):
        Fig.savefig(os.path.join(Here, f"{Name}.{Ext}"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(Fig)
    print("wrote", Name)


def LoadSweeps():
    Desc = pd.read_csv(os.path.join(DataDir, "DescriptorSweep_Summary.csv")).rename(columns={"Setting": "Variant"})
    Red = pd.read_csv(os.path.join(DataDir, "ReductionSweep_Summary.csv"))
    Columns = ["Variant", "GateChain", "GateChainAbsDiff"]
    Both = pd.concat([Desc[Columns], Red[Columns]], ignore_index=True)
    Both["Counts"] = Both.GateChain.map(lambda S: [int(V) for V in S.split("/")])
    return Both


# ------------------------------------------------------------------ Figure 1: the gate ---
def FigureGate():
    Sweeps = LoadSweeps()
    Counts = np.array(Sweeps.Counts.tolist())                 # (9 variants, 4 temperatures)
    Fig, (AxA, AxB) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.95})

    X = np.arange(len(Temperatures))
    Offsets = np.linspace(-0.24, 0.24, len(Counts))
    for K in range(len(Temperatures)):
        AxA.plot([X[K] - 0.38, X[K] + 0.38], [Paper1Chain[K]] * 2, color=Ink, linewidth=1.3,
                 solid_capstyle="butt", zorder=2)
        AxA.scatter(X[K] + Offsets, np.sort(Counts[:, K]), s=13, color=Blue, edgecolor="white",
                    linewidth=0.4, zorder=3)
    AxA.set_xticks(X)
    AxA.set_xticklabels([f"{T} K" for T in Temperatures])
    AxA.set_xlim(-0.6, 3.6)
    AxA.set_ylim(0, 80)
    AxA.set_ylabel("carbon atoms in chains after 140 ps")
    AxA.annotate("line: counted with bond rules\n(published)", xy=(X[1] - 0.3, Paper1Chain[1] - 0.8),
                 xytext=(X[0] - 0.45, 14), fontsize=7.5, color=Ink, va="center",
                 arrowprops={"arrowstyle": "-", "color": InkMuted, "linewidth": 0.6, "shrinkB": 1})
    AxA.annotate("dots: learned states,\nnine different settings", xy=(X[2] + 0.2, Counts[:, 2].max() + 1.5),
                 xytext=(X[0] - 0.45, 66), fontsize=7.5, color=Blue, va="center",
                 arrowprops={"arrowstyle": "-", "color": Blue, "linewidth": 0.6, "shrinkB": 1})
    PanelTitle(AxA, "a", "The learned states recover the known count", X=-0.2)

    Order = Sweeps.iloc[::-1].reset_index(drop=True)
    Y = np.arange(len(Order))
    AxB.hlines(Y, 0, Order.GateChainAbsDiff, color=Blue, linewidth=1.4, zorder=2)
    AxB.scatter(Order.GateChainAbsDiff, Y, s=26, color=Blue, zorder=3)
    for Yk, V in zip(Y, Order.GateChainAbsDiff):
        AxB.text(V + 0.45, Yk, str(int(V)), va="center", fontsize=7.5, color=Ink)
    AxB.set_yticks(Y)
    AxB.set_yticklabels([VariantNames[V] for V in Order.Variant])
    AxB.tick_params(axis="y", length=0)
    AxB.set_xlim(0, 12)
    AxB.set_xticks([0, 4, 8, 12])
    AxB.set_ylim(-0.7, len(Order) - 0.3)
    AxB.set_xlabel("difference from the published count\n(atoms, summed over the four temperatures; 183 in total)")
    AxB.axhline(4.5, color=Rule, linewidth=0.8)
    AxB.text(12, 8.35, "descriptor", fontsize=7, color=InkMuted, ha="right", va="center")
    AxB.text(12, 4.15, "PCA and seed", fontsize=7, color=InkMuted, ha="right", va="center")
    PanelTitle(AxB, "b", "The difference stays small whatever the settings", X=-0.72)
    Save(Fig, "Fig1_Gate")


# ----------------------------------------------------- Figure 2: a continuum, not clusters ---
def FigureContinuum():
    Sample = pd.read_csv(os.path.join(DataDir, "CarbonPcaSample.csv"))
    Hdb = pd.read_csv(os.path.join(Here, "..", "Graveyard", "20260828_HdbscanSweep.csv"))
    KSel = json.load(open(os.path.join(DataDir, "KSelection_ZrC.json")))["Selection"]

    Fig = plt.figure(figsize=(7.2, 6.4))
    Grid = Fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=0.42, wspace=0.3)
    AxA, AxB = Fig.add_subplot(Grid[0, 0]), Fig.add_subplot(Grid[0, 1])
    AxC, AxD = Fig.add_subplot(Grid[1, 0]), Fig.add_subplot(Grid[1, 1])

    def Scatter(Ax, Groups, LegendTitle):
        for Mask, Text, Colour in Groups:
            Part = Sample[Mask]
            Ax.scatter(Part.PC1, Part.PC2, s=3, color=Colour, alpha=0.55, linewidths=0, rasterized=True)
            Ax.scatter([], [], s=20, color=Colour, label=f"{Text} ({100 * len(Part) / len(Sample):.0f} %)")
        Ax.set_xlabel("principal component 1 (63 % of variance)")
        Ax.set_xlim(-0.32, 0.95)
        Ax.set_ylim(-0.5, 0.66)
        Ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, title=LegendTitle,
                  title_fontsize=7.5, alignment="left", labelspacing=0.3)

    Scatter(AxA, [(Sample.RuleLabel == "Lattice", "in the carbide lattice", Blue),
                  (Sample.RuleLabel == "Chain", "in a C–C chain", Orange),
                  (Sample.RuleLabel == "Displaced", "off its lattice site", Aqua)],
            "Carbon, by bond-rule label")
    AxA.set_ylabel("principal component 2 (13 %)")
    PanelTitle(AxA, "a", "Lattice and chain carbon sit apart ...", X=-0.13)

    Scatter(AxB, [(Sample.NO == 0, "no oxygen neighbour", InkMuted),
                  (Sample.NO == 1, "one oxygen neighbour", Blue),
                  (Sample.NO >= 2, "two or more", Orange)],
            "Same points, by oxygen neighbours")
    AxB.set_yticklabels([])
    PanelTitle(AxB, "b", "... but oxygen-loaded carbon forms no islands", X=-0.03)
    AxA.text(0.03, 0.03, "12 000 of 94 037 carbon environments, all temperatures.\n"
             "Labels were added after the fit and played no part in it.",
             transform=AxA.transAxes, fontsize=6.8, color=InkMuted, va="bottom", ha="left")

    Elements = ["C", "O", "Zr"]
    Rng = np.random.default_rng(7)
    for K, El in enumerate(Elements):
        Noise = Hdb.loc[Hdb.Element == El, "Noise"].to_numpy() * 100
        AxC.scatter(K + Rng.uniform(-0.13, 0.13, len(Noise)), Noise, s=16, color=InkSoft, alpha=0.8,
                    linewidths=0, zorder=3)
    AxC.set_xticks(range(len(Elements)))
    AxC.set_xticklabels([ElementNames[El] for El in Elements])
    AxC.tick_params(axis="x", length=0)
    AxC.set_xlim(-0.5, 2.5)
    AxC.set_ylim(0, 100)
    AxC.set_yticks([0, 25, 50, 75, 100])
    AxC.set_ylabel("environments left unassigned (%)")
    AxC.text(2.45, 93, "one dot per HDBSCAN setting", fontsize=7, color=InkMuted, ha="right", va="center")
    for Level in (25, 50, 75):
        AxC.axhline(Level, color=Rule, linewidth=0.5, zorder=1)
    PanelTitle(AxC, "c", "Density clustering leaves much unassigned", X=-0.13)

    Styles = {"C": "-", "O": "--", "Zr": ":"}
    for El in Elements:
        Curve = pd.DataFrame(KSel[El]["Curve"])
        Gain = 100 * (Curve.HeldOutLL - Curve.HeldOutLL.iloc[0]) / (Curve.HeldOutLL.iloc[-1] - Curve.HeldOutLL.iloc[0])
        KStar = int(KSel[El]["KStar"])
        AxD.plot(Curve.K, Gain, color=InkSoft, linewidth=1.2, linestyle=Styles[El],
                 label=f"{ElementNames[El]}: {KStar} states")
        AxD.scatter([KStar], [float(Gain[Curve.K == KStar].iloc[0])], s=18, color=Ink, zorder=4)
    AxD.axhline(95, color=Rule, linewidth=0.8, zorder=1)
    AxD.text(2.3, 96.5, "95 % of the gain", fontsize=7, color=InkMuted, va="bottom")
    AxD.set_xlim(1.5, 25.5)
    AxD.set_ylim(0, 108)
    AxD.set_yticks([0, 25, 50, 75, 100])
    AxD.set_xlabel("number of mixture states")
    AxD.set_ylabel("held-out likelihood gain (%)")
    AxD.legend(loc="lower right", handlelength=2.4, borderaxespad=0.6, title="dot: number chosen",
               title_fontsize=7, alignment="left")
    PanelTitle(AxD, "d", "A mixture needs 16 to 20 states to tile it", X=-0.13)
    Save(Fig, "Fig2_Continuum")


# --------------------------------------------------------- Figure 3: which events are stable ---
def ReadableClass(Name):
    Change = Name.split(": ")[1]
    From, To = Change.split(" > ")
    return f"{StateNames[From]}  →  {StateNames[To]}"


def FigureStability():
    Desc = pd.read_csv(os.path.join(DataDir, "DescriptorSweep_ClassCounts.csv")).set_index("Class")
    Red = pd.read_csv(os.path.join(DataDir, "ReductionSweep_ClassCounts.csv")).set_index("Class")
    Table = pd.DataFrame({"Descriptor": Desc.CV, "Reduction": Red.CV})
    Table["Worst"] = Table[["Descriptor", "Reduction"]].max(axis=1)
    Table["Typical"] = pd.concat([Desc.drop(columns="CV").median(axis=1),
                                  Red.drop(columns="CV").median(axis=1)], axis=1).max(axis=1)
    Table = Table.sort_values("Worst", ascending=False)
    NStable, NUnstable = int((Table.Worst < 0.2).sum()), int((Table.Worst >= 0.4).sum())
    print(f"  {len(Table)} event classes: {NStable} with spread below 20 %, {NUnstable} at 40 % or more")

    Fig, Ax = plt.subplots(figsize=(6.0, 5.6))
    Y = np.arange(len(Table))
    Top = len(Table) - 0.3
    Ax.axvspan(0, 20, color=Blue, alpha=0.07, linewidth=0, zorder=0)
    Ax.axvspan(40, 160, color=Orange, alpha=0.07, linewidth=0, zorder=0)
    for Yk, (_, Row) in zip(Y, Table.iterrows()):
        Values = [100 * V for V in (Row.Descriptor, Row.Reduction) if pd.notna(V)]
        Ax.plot([min(Values), max(Values)], [Yk, Yk], color=InkMuted, linewidth=0.9, zorder=2)
    Ax.scatter(100 * Table.Descriptor, Y, s=22, color=Ink, zorder=3, label="descriptor settings varied")
    Ax.scatter(100 * Table.Reduction, Y, s=22, facecolor="white", edgecolor=Ink, linewidth=0.9, zorder=3,
               label="PCA size or random seed varied")
    Ax.set_yticks(Y)
    Ax.set_yticklabels([ReadableClass(C) for C in Table.index])
    Ax.tick_params(axis="y", length=0)
    Ax.set_ylim(-0.8, Top)
    Ax.set_xlim(0, 160)
    Ax.set_xticks([0, 20, 40, 80, 120, 160])
    Ax.set_xlabel("spread of the event count across settings (coefficient of variation, %)")
    Ax.text(10, Top + 0.15, "stable", fontsize=7.5, color=Blue, ha="center", va="bottom", fontweight="bold")
    Ax.text(100, Top + 0.15, "depends on the settings", fontsize=7.5, color=Orange, ha="center",
            va="bottom", fontweight="bold")
    Ax.text(-0.62, 1.07, "How much each event count moves when the settings change", transform=Ax.transAxes,
            fontsize=8.5, fontweight="bold", color=Ink, va="bottom")
    Ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, handletextpad=0.2, columnspacing=1.5)
    for Yk, (_, Row) in zip(Y, Table.iterrows()):
        Ax.text(164, Yk, f"{int(round(Row.Typical))}", fontsize=7, color=InkMuted, va="center", ha="left",
                clip_on=False)
    Ax.text(164, Top + 0.15, "events", fontsize=7, color=InkMuted, va="bottom", ha="left", clip_on=False)
    Save(Fig, "Fig3_ClassStability")


# ----------------------------------------------------------------- Figure 4: the kill test ---
def FigureKillTest():
    Auc = pd.read_csv(os.path.join(DataDir, "KillTest3_Auc.csv"))
    Fig, Ax = plt.subplots(figsize=(4.6, 1.9))
    Y = np.arange(len(Auc))[::-1]
    Ax.barh(Y, Auc.Auc - 0.5, left=0.5, height=0.42, color=[InkSoft, InkSoft, Blue], zorder=2)
    for Yk, V in zip(Y, Auc.Auc):
        Ax.text(V + 0.008, Yk, f"{V:.3f}", va="center", fontsize=7.5, color=Ink)
    Ax.set_yticks(Y)
    Ax.set_yticklabels(Auc.Features)
    Ax.tick_params(axis="y", length=0)
    Ax.set_xlim(0.5, 1.0)
    Ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    Ax.set_xticklabels(["0.5\nchance", "0.6", "0.7", "0.8", "0.9", "1.0\nperfect"])
    Ax.set_ylim(-0.6, len(Auc) - 0.4)
    Ax.set_xlabel("AUC for predicting what a carbon atom does in the next 5 ps\n(tested on atoms the model has not seen)")
    Ax.text(-0.93, 1.08, "The learned state adds nothing to bond counts", transform=Ax.transAxes,
            fontsize=8.5, fontweight="bold", color=Ink, va="bottom")
    Save(Fig, "Fig4_KillTest")


if __name__ == "__main__":
    FigureGate()
    FigureContinuum()
    FigureStability()
    FigureKillTest()
