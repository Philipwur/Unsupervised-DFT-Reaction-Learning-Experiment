"""Figure 3: how much each event count moves when the settings change.

One row per event class, most stable at the top. The value is the coefficient of variation of
the event count, once across the four descriptor settings (filled) and once across the PCA and
seed variants (open). A class that appears in only one of the two sweeps has one symbol. The
shaded region starts at 40%. The right-hand axis gives the typical number of events of the
class in 16 cells over 140 ps (the larger of the two sweep medians).

Reads  Data/DescriptorSweep_ClassCounts.csv, Data/ReductionSweep_ClassCounts.csv
Writes Fig3_ClassStability.pdf and .png, and Data/Fig3_ClassStability.csv with the plotted values
Run:   python Fig3_ClassStability.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

Here = Path(__file__).resolve().parent
C_MARK = fs.INK

StateNames = {
    "Lattice": "lattice C",
    "Lattice_O1": "lattice C–O",
    "Lattice_O2": "lattice C(–O)$_2$",
    "Chain": "chain C",
    "Chain_O1": "chain C–O",
    "Chain_O2": "chain C(–O)$_2$",
    "Removed": "removed as CO/CO$_2$",
    "O2_gas": "O$_2$ gas",
    "O2_ads": "O$_2$ adsorbed",
    "O_onC": "O on carbon",
    "O_scale": "O in the oxide",
}


def ReadableClass(Name):
    From, To = Name.split(": ")[1].split(" > ")
    return f"{StateNames[From]} → {StateNames[To]}"


def LoadTable():
    Desc = pd.read_csv(Here / "Data" / "DescriptorSweep_ClassCounts.csv").set_index("Class")
    Red = pd.read_csv(Here / "Data" / "ReductionSweep_ClassCounts.csv").set_index("Class")
    Table = pd.DataFrame({"Descriptor": 100 * Desc.CV, "Reduction": 100 * Red.CV})
    Table["Worst"] = Table[["Descriptor", "Reduction"]].max(axis=1)
    Table["Events"] = pd.concat([Desc.drop(columns="CV").median(axis=1),
                                 Red.drop(columns="CV").median(axis=1)], axis=1).max(axis=1).round().astype(int)
    return Table.sort_values("Worst", ascending=False)        # last row is drawn at the top


def PanelSpread(Ax, Table):
    Y = np.arange(len(Table))
    Ax.axvspan(40, 170, color=fs.FILL, lw=0, zorder=0)
    for Yk, (_, Row) in zip(Y, Table.iterrows()):
        Values = [V for V in (Row.Descriptor, Row.Reduction) if pd.notna(V)]
        Ax.plot([min(Values), max(Values)], [Yk, Yk], color=fs.RULE, lw=0.9, zorder=1)
    Ax.plot(Table.Descriptor, Y, ls="none", zorder=3, markersize=4.4, label="Descriptor varied",
            **fs.marker(C_MARK, "o"))
    Ax.plot(Table.Reduction, Y, ls="none", zorder=3, markersize=4.4, label="PCA size or seed varied",
            **fs.marker(C_MARK, "o", filled=False))
    Ax.set_yticks(Y)
    Ax.set_yticklabels([ReadableClass(C) for C in Table.index], fontsize=8.5)
    Ax.tick_params(axis="y", length=0)
    Ax.set_ylim(-0.8, len(Table) - 0.2)
    Ax.set_xlim(-4, 160)
    Ax.set_xticks([0, 20, 40, 80, 120, 160])
    Ax.set_xlabel("Spread of the event count across settings (%)")
    fs.legend(Ax, loc="lower left", bbox_to_anchor=(0.03, 0.01))

    Right = Ax.twinx()                                         # same rows, labelled with the event counts
    Right.set_ylim(Ax.get_ylim())
    Right.set_yticks(Y)
    Right.set_yticklabels(Table.Events, fontsize=8.5, color=fs.MUTED)
    Right.tick_params(axis="y", length=0)
    Right.set_ylabel("Typical number of events", color=fs.MUTED)


def Main():
    Table = LoadTable()
    fs.style()
    Fig, Ax = fs.figure(fs.TEXT_WIDTH_MM, 128)
    PanelSpread(Ax, Table)
    Fig.tight_layout(pad=0.4)
    fs.save(Fig, Here / "Fig3_ClassStability")

    Out = Table.iloc[::-1].copy()
    Out.insert(0, "Event", [ReadableClass(C).replace("$_2$", "2") for C in Out.index])
    Out.round(1).to_csv(Here / "Data" / "Fig3_ClassStability.csv")
    print(f"{len(Table)} event classes: {(Table.Worst < 20).sum()} with spread below 20%, "
          f"{(Table.Worst >= 40).sum()} at 40% or more")


if __name__ == "__main__":
    Main()
