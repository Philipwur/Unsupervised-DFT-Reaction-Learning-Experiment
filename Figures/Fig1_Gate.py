"""Figure 1: the validation gate.

(a) Chain carbons after 140 ps at each temperature: the count from bond rules published in
    Paper 1 (line) against the count from the learned states under nine settings (circles,
    spread sideways so they do not overlap).
(b) For each of the nine settings, the difference from the published count in atoms, summed
    over the four temperatures. 183 chain carbons in total.

Reads  Data/DescriptorSweep_Summary.csv, Data/ReductionSweep_Summary.csv
Writes Fig1_Gate.pdf and Fig1_Gate.png next to this script
Run:   python Fig1_Gate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

Here = Path(__file__).resolve().parent
C_RULES, C_CHAIN = fs.INK, fs.GREEN

Temperatures = [873, 973, 1073, 1273]
Paper1Chain = [35, 31, 48, 69]
SettingNames = {
    "r4.0": "SOAP cutoff 4.0 Å",
    "r5.0": "SOAP cutoff 5.0 Å",
    "r6.5": "SOAP cutoff 6.5 Å",
    "s0.35": "SOAP width 0.35 Å",
    "reference (PerComp, K95)": "Reference",
    "Pca90": "PCA keeps 90%",
    "Pca99": "PCA keeps 99%",
    "SeedA": "Other seed A",
    "SeedB": "Other seed B",
}


def LoadSettings():
    Desc = pd.read_csv(Here / "Data" / "DescriptorSweep_Summary.csv").rename(columns={"Setting": "Variant"})
    Red = pd.read_csv(Here / "Data" / "ReductionSweep_Summary.csv")
    Columns = ["Variant", "GateChain", "GateChainAbsDiff"]
    Both = pd.concat([Desc[Columns], Red[Columns]], ignore_index=True)
    Both["Counts"] = Both.GateChain.map(lambda Text: [int(V) for V in Text.split("/")])
    return Both


def PanelCounts(Ax, Settings):
    Counts = np.array(Settings.Counts.tolist())               # (settings, temperatures)
    Shift = np.linspace(-0.27, 0.27, len(Counts))
    for K, Published in enumerate(Paper1Chain):
        Ax.plot([K - 0.4, K + 0.4], [Published] * 2, color=C_RULES, lw=1.1, zorder=2,
                label="Bond rules (Paper 1)" if K == 0 else None)
        Ax.plot(K + Shift, np.sort(Counts[:, K]), ls="none", zorder=3, markersize=3.6, markeredgewidth=0.9,
                label="Learned states" if K == 0 else None, **fs.marker(C_CHAIN, "o", filled=False))
    Ax.set_xticks(range(len(Temperatures)))
    Ax.set_xticklabels(Temperatures)
    Ax.set_xlim(-0.6, 3.6)
    Ax.set_ylim(24, 78)
    Ax.set_yticks([30, 40, 50, 60, 70])
    Ax.set_xlabel("Temperature (K)")
    Ax.set_ylabel("Chain carbons after 140 ps")
    fs.legend(Ax, loc="upper left", handlelength=1.4)


def PanelDifference(Ax, Settings):
    Rows = Settings.iloc[::-1].reset_index(drop=True)          # first setting at the top
    Y = np.arange(len(Rows))
    Ax.hlines(Y, 0, Rows.GateChainAbsDiff, color=fs.RULE, lw=0.9, zorder=1)
    Ax.plot(Rows.GateChainAbsDiff, Y, ls="none", zorder=3, **fs.marker(C_RULES, "s"))
    Ax.axhline(4.5, color=fs.PALE, lw=0.8, zorder=0)           # descriptor settings above, PCA and seed below
    Ax.set_yticks(Y)
    Ax.set_yticklabels([SettingNames[V] for V in Rows.Variant])
    Ax.tick_params(axis="y", length=0)
    Ax.set_ylim(-0.7, len(Rows) - 0.3)
    Ax.set_xlim(-0.6, 9.2)
    Ax.set_xticks([0, 2, 4, 6, 8])
    Ax.set_xlabel("Difference from Paper 1 (atoms)")


def Main():
    Settings = LoadSettings()
    fs.style()
    Fig, (A, B) = fs.figure(fs.TEXT_WIDTH_MM, 62, ncols=2, gridspec_kw={"width_ratios": [1, 1.05]})
    PanelCounts(A, Settings)
    PanelDifference(B, Settings)
    fs.letters((A, B))
    Fig.tight_layout(pad=0.4, w_pad=1.4)
    fs.save(Fig, Here / "Fig1_Gate")

    print("published chain carbons:", Paper1Chain, "total", sum(Paper1Chain))
    for _, Row in Settings.iterrows():
        print(f"  {SettingNames[Row.Variant]:22s} {Row.GateChain:14s} difference {int(Row.GateChainAbsDiff)}")


if __name__ == "__main__":
    Main()
