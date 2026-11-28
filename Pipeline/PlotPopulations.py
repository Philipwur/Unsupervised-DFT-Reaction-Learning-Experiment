"""State populations against time: mean number of atoms per family state, per
temperature, from the Stage-5 confirmed timelines. One panel per state (for the
chosen species), four temperature lines, direct-labelled at the right edge.

Usage (from Pipeline/):
    python PlotPopulations.py --tag Pooled --dataset ZrCN_0.5 --species N
    python PlotPopulations.py --tag ZrC --dataset ZrC --species C --grid-ps 1

Output: Figures/Populations/<tag>/<dataset>_<species>.png and the underlying table
        Cache/Stage5_Events/<tag>/<dataset>/<level>/Populations_<species>.csv
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config      # noqa: E402
import Plotting    # noqa: E402

TempColours = {873: Plotting.Series[0], 973: Plotting.Series[1], 1073: Plotting.Series[2],
               1273: "#eda100"}


def StateSeries(Timeline, Grid):
    """Confirmed state at every grid time (state = last entry confirmed at or before t)."""
    States = np.array([S for S, _, _ in Timeline])
    Confirmed = np.array([C for _, _, C in Timeline])
    Idx = np.searchsorted(Confirmed, Grid, side="right") - 1
    Out = np.where(Idx >= 0, States[np.clip(Idx, 0, None)], "")
    return Out


def Main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--tag", default="Pooled")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--species", default="C")
    Parser.add_argument("--grid-ps", type=float, default=1.0)
    Parser.add_argument("--horizon-ps", type=float, default=None)
    Args = Parser.parse_args()

    TlDir = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Args.dataset, Args.level, "Timelines")
    Rows = []
    Horizon = Args.horizon_ps
    for Temp in Config.Temperatures:
        for Sim in Config.SimIndices:
            Path = os.path.join(TlDir, f"{Config.TrajectoryName(Temp, Sim)}.json")
            if not os.path.exists(Path):
                continue
            Tl = json.load(open(Path))
            End = Tl["LastTimePs"] if Horizon is None else min(Horizon, Tl["LastTimePs"])
            Grid = np.arange(0.0, End + 1e-9, Args.grid_ps)
            for A in Tl["Atoms"].values():
                if A["Species"] != Args.species:
                    continue
                S = StateSeries(A["Timeline"], Grid)
                Present = (Grid >= A["FirstPs"]) & (S != "") & (S != "Removed")
                for State in np.unique(S[Present]):
                    Mask = Present & (S == State)
                    Rows.append(pd.DataFrame({"Temp": Temp, "Sim": Sim, "TimePs": Grid[Mask], "State": State}))
    if not Rows:
        raise SystemExit("no timelines found")
    D = pd.concat(Rows, ignore_index=True)
    Counts = D.groupby(["State", "Temp", "TimePs"]).size().rename("Atoms")
    FullIndex = pd.MultiIndex.from_product([sorted(D.State.unique()), sorted(D.Temp.unique()),
                                            np.round(np.arange(0.0, D.TimePs.max() + 1e-9, Args.grid_ps), 6)],
                                           names=["State", "Temp", "TimePs"])
    Counts = Counts.reindex(FullIndex, fill_value=0).reset_index()
    NCells = D.groupby("Temp").Sim.nunique()
    Counts["MeanAtoms"] = Counts.Atoms / Counts.Temp.map(NCells)
    OutDir = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Args.dataset, Args.level)
    Counts.to_csv(os.path.join(OutDir, f"Populations_{Args.species}.csv"), index=False, float_format="%.3f")

    import matplotlib.pyplot as plt
    States = Counts.groupby("State").MeanAtoms.max().sort_values(ascending=False)
    States = States[States >= 0.5].index.tolist()
    NCols = 3
    NRows = int(np.ceil(len(States) / NCols))
    Fig, Axes = plt.subplots(NRows, NCols, figsize=(4.2 * NCols, 2.9 * NRows), squeeze=False)
    for Ax in Axes.ravel():
        Ax.axis("off")
    for K, State in enumerate(States):
        Ax = Axes.ravel()[K]
        Ax.axis("on")
        for Temp in Config.Temperatures:
            G = Counts[(Counts.State == State) & (Counts.Temp == Temp)].sort_values("TimePs")
            if len(G) == 0:
                continue
            Y = G.MeanAtoms.rolling(5, center=True, min_periods=1).mean()
            Ax.plot(G.TimePs, Y, color=TempColours[Temp], linewidth=1.6)
            Ax.annotate(f"{Temp} K", xy=(G.TimePs.iloc[-1], Y.iloc[-1]), xytext=(3, 0),
                        textcoords="offset points", fontsize=7, color=Plotting.InkSecondary, va="center")
        Ax.set_title(f"{Args.species}: {State}", loc="left")
        Ax.set_xlabel("time (ps)")
        Ax.set_ylabel("atoms per cell")
        Ax.set_ylim(bottom=0)
    Fig.suptitle(f"{Args.tag} dictionary, {Args.dataset}: {Args.species} state populations "
                 f"(mean over cells, 5 ps smoothing)", x=0.01, ha="left", fontsize=11)
    Fig.tight_layout()
    Path = os.path.join(Config.FiguresDir, "Populations", Args.tag, f"{Args.dataset}_{Args.species}.png")
    Plotting.SavePng(Fig, Path)
    print(f"wrote {Path}")


if __name__ == "__main__":
    Main()
