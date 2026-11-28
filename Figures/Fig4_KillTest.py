"""Figure 4: the decisive test.

AUC for predicting whether an oxygen-loaded lattice carbon gains a second oxygen within 5 ps,
for three sets of features. Cross-validation grouped by atom, so the model is always tested on
atoms it has not seen. The bars start at 0.5, which is chance. The bar with the learned state
is the coloured one.

Reads  Data/KillTest3_Auc.csv (mean AUC printed by KillTests/Test3_FatePrediction.py)
Writes Fig4_KillTest.pdf and Fig4_KillTest.png next to this script
Run:   python Fig4_KillTest.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

Here = Path(__file__).resolve().parent
C_RULES, C_LEARNED = fs.PALE, fs.ORANGE

Labels = {
    "Bond counts": "Bond counts",
    "Bond counts + depth": "Bond counts\nand depth",
    "Bond counts + depth + learned state": "Bond counts, depth\nand learned state",
}


def PanelAuc(Ax, Auc):
    Y = np.arange(len(Auc))[::-1]
    Colours = [C_LEARNED if "learned" in Name else C_RULES for Name in Auc.Features]
    Ax.barh(Y, Auc.Auc - 0.5, left=0.5, height=0.5, color=Colours, edgecolor=fs.INK, linewidth=0.8, zorder=2)
    for Yk, Value in zip(Y, Auc.Auc):
        Ax.text(Value + 0.012, Yk, f"{Value:.3f}", va="center", fontsize=8.5)
    Ax.set_yticks(Y)
    Ax.set_yticklabels([Labels[Name] for Name in Auc.Features])
    Ax.tick_params(axis="y", length=0)
    Ax.set_ylim(-0.6, len(Auc) - 0.4)
    Ax.set_xlim(0.5, 1.0)
    Ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    Ax.set_xlabel("AUC (0.5 is chance, 1 is perfect)")


def Main():
    Auc = pd.read_csv(Here / "Data" / "KillTest3_Auc.csv")
    fs.style()
    Fig, Ax = fs.figure(96, 44)
    PanelAuc(Ax, Auc)
    Fig.tight_layout(pad=0.4)
    fs.save(Fig, Here / "Fig4_KillTest")
    for _, Row in Auc.iterrows():
        print(f"  {Row.Features:38s} AUC {Row.Auc:.3f}")


if __name__ == "__main__":
    Main()
