"""Stage 7: reaction pathways from the per-atom state series.

A pathway is the ordered list of confirmed states an atom visits from its first state
to the horizon, with "Removed" as a terminal state. Two rankings:
  1. Empirical: how many atoms follow each exact path (per species and temperature),
     and the same as atoms per cell per 100 ps.
  2. Markov: from the empirical branching probabilities P(from -> to) = n(from -> to) /
     n(from -> any), the most probable simple paths from a start state to each terminal
     state (depth-first enumeration with probability pruning). This ranks routes even
     when no single atom has completed them within the window.
Also written: the branching table (the state network) and the outcome distribution at
the horizon per species and temperature.

Usage (from Pipeline/):
    python Stage7_Pathways.py --tag Pooled --dataset ZrC --level family
    python Stage7_Pathways.py --tag PerComp_ZrCN_0.5 --dataset ZrCN_0.5 --horizon-ps 170

Inputs : Cache/Stage5_Events/<tag>/<dataset>/<level>/Timelines/<traj>.json
Outputs: Cache/Stage7_Pathways/<tag>/<dataset>/<level>/
    Paths.csv        Species, Path, N (atoms), N873..N1273, AtomsPerCellPer100ps, Initial (share of atoms present from frame 1)
    Branching.csv    Species, From, To, N, P (branching probability), Reversal share
    MarkovPaths.csv  Species, Start, End, Path, Probability
    Outcomes.csv     Species, Temp, State at horizon, N
Figures: Figures/Stage7_Pathways/<tag>/<dataset>/<level>/Paths_<species>.png
"""

import os
import sys
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config      # noqa: E402
import Plotting    # noqa: E402

StageName = "Stage7_Pathways"
TempColours = {873: Plotting.Series[0], 973: Plotting.Series[1], 1073: Plotting.Series[2], 1273: "#eda100"}


def LoadTimelines(Tag, Dataset, Level, HorizonPs):
    TlDir = os.path.join(Config.CacheDir, "Stage5_Events", Tag, Dataset, Level, "Timelines")
    Atoms = []
    NCells = Counter()
    for Temp in Config.Temperatures:
        for Sim in Config.SimIndices:
            Path = os.path.join(TlDir, f"{Config.TrajectoryName(Temp, Sim)}.json")
            if not os.path.exists(Path):
                continue
            Tl = json.load(open(Path))
            NCells[Temp] += 1
            FirstPs = min(A["FirstPs"] for A in Tl["Atoms"].values())
            End = min(HorizonPs, Tl["LastTimePs"])
            for AtomId, A in Tl["Atoms"].items():
                States = [S for S, _, Conf in A["Timeline"] if Conf <= End]
                if not States:
                    continue
                Collapsed = [States[0]] + [S for K, S in enumerate(States[1:], 1) if S != States[K - 1]]
                Atoms.append({"Temp": Temp, "Sim": Sim, "AtomId": int(AtomId), "Species": A["Species"],
                              "Initial": A["FirstPs"] <= FirstPs + 1e-6, "Path": Collapsed,
                              "Outcome": Collapsed[-1]})
    return Atoms, NCells


def EmpiricalPaths(Atoms, NCells, HorizonPs):
    Rows = []
    Key = defaultdict(lambda: {"N": 0, "Initial": 0, "ByT": Counter()})
    for A in Atoms:
        K = (A["Species"], " > ".join(A["Path"]))
        Key[K]["N"] += 1
        Key[K]["Initial"] += int(A["Initial"])
        Key[K]["ByT"][A["Temp"]] += 1
    TotalCells = sum(NCells.values())
    for (Sp, Path), V in Key.items():
        Row = {"Species": Sp, "Path": Path, "Steps": Path.count(">"), "N": V["N"],
               "AtomsPerCellPer100ps": V["N"] / TotalCells / HorizonPs * 100.0,
               "Initial": V["Initial"] / V["N"]}
        for T in Config.Temperatures:
            Row[f"N{T}"] = V["ByT"].get(T, 0)
        Rows.append(Row)
    return pd.DataFrame(Rows).sort_values(["Species", "N"], ascending=[True, False])


def Branching(Atoms):
    Count = Counter()
    Rev = Counter()
    for A in Atoms:
        P = A["Path"]
        for K in range(len(P) - 1):
            Count[(A["Species"], P[K], P[K + 1])] += 1
            if K + 2 < len(P) and P[K + 2] == P[K]:
                Rev[(A["Species"], P[K], P[K + 1])] += 1
    Out = Counter()
    for (Sp, F, _), N in Count.items():
        Out[(Sp, F)] += N
    Rows = [{"Species": Sp, "From": F, "To": T, "N": N, "P": N / Out[(Sp, F)], "Reversal": Rev[(Sp, F, T)] / N}
            for (Sp, F, T), N in Count.items()]
    return pd.DataFrame(Rows).sort_values(["Species", "From", "N"], ascending=[True, True, False])


def MarkovPaths(Branch, MaxDepth=6, MinProb=1e-3, TopK=15, MinBranch=5):
    """Most probable simple paths. Branches with fewer than MinBranch observed transitions
    are ignored, so a single rare event cannot open a high-probability route."""
    Rows = []
    for Sp, G in Branch.groupby("Species"):
        Next = defaultdict(list)
        for R in G[G.N >= MinBranch].itertuples():
            Next[R.From].append((R.To, R.P))
        Starts = [S for S in G.From.unique() if S.startswith(("Lattice", "O2_gas")) and "_" not in S.replace("O2_gas", "")]
        Terminals = set(["Removed"])
        for Start in Starts:
            Found = []

            def Walk(State, Prob, Path):
                if len(Path) > MaxDepth or Prob < MinProb:
                    return
                for To, P in Next.get(State, []):
                    if To in Path:
                        continue
                    NewProb = Prob * P
                    Found.append((To, NewProb, Path + [To]))
                    if To not in Terminals:
                        Walk(To, NewProb, Path + [To])

            Walk(Start, 1.0, [Start])
            Found.sort(key=lambda F: -F[1])
            for End, Prob, Path in Found[:TopK]:
                Rows.append({"Species": Sp, "Start": Start, "End": End, "Path": " > ".join(Path),
                             "Probability": Prob, "Steps": len(Path) - 1})
    return pd.DataFrame(Rows)


def PathFigure(Paths, Species, NCells, Path, Top=12):
    import matplotlib.pyplot as plt
    Sub = Paths[(Paths.Species == Species) & (Paths.Steps >= 1)].head(Top)
    if len(Sub) == 0:
        return
    Fig, Ax = plt.subplots(figsize=(10, 0.42 * len(Sub) + 1.6))
    Left = np.zeros(len(Sub))
    for T in Config.Temperatures:
        Vals = Sub[f"N{T}"].to_numpy() / max(NCells.get(T, 1), 1)
        Ax.barh(np.arange(len(Sub)), Vals, left=Left, color=TempColours[T], label=f"{T} K", height=0.66)
        Left += Vals
    Ax.set_yticks(np.arange(len(Sub)))
    Ax.set_yticklabels(Sub.Path.str.replace(" > ", " → "), fontsize=8.5)
    Ax.invert_yaxis()
    Ax.set_xlabel("atoms per cell following the path, one segment per temperature (bar total = sum over the four temperatures)")
    Ax.set_title(f"{Species}: most followed paths (paths with at least one step)", loc="left")
    Ax.legend(fontsize=8, loc="lower right")
    Fig.tight_layout()
    Plotting.SavePng(Fig, Path)


def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Args = Parser.parse_args()

    Atoms, NCells = LoadTimelines(Args.tag, Args.dataset, Args.level, Args.horizon_ps)
    if not Atoms:
        raise SystemExit("no timelines found")
    OutDir = Config.StageCacheDir(StageName, os.path.join(Args.tag, Args.dataset, Args.level))
    FigDir = os.path.join(Config.FiguresDir, StageName, Args.tag, Args.dataset, Args.level)

    Paths = EmpiricalPaths(Atoms, NCells, Args.horizon_ps)
    Branch = Branching(Atoms)
    Markov = MarkovPaths(Branch)
    Outcomes = pd.DataFrame([{"Species": A["Species"], "Temp": A["Temp"], "Outcome": A["Outcome"], "Initial": A["Initial"]} for A in Atoms])
    Outcomes = Outcomes[Outcomes.Initial].groupby(["Species", "Temp", "Outcome"]).size().rename("N").reset_index()

    Paths.to_csv(os.path.join(OutDir, "Paths.csv"), index=False, float_format="%.4g")
    Branch.to_csv(os.path.join(OutDir, "Branching.csv"), index=False, float_format="%.4g")
    Markov.to_csv(os.path.join(OutDir, "MarkovPaths.csv"), index=False, float_format="%.4g")
    Outcomes.to_csv(os.path.join(OutDir, "Outcomes.csv"), index=False)
    for Sp in sorted(Paths.Species.unique()):
        PathFigure(Paths, Sp, NCells, os.path.join(FigDir, f"Paths_{Sp}.png"))

    print(f"{StageName}: {len(Atoms)} atom paths, {len(Paths)} distinct, horizon {Args.horizon_ps} ps, "
          f"cells {dict(NCells)}")
    with pd.option_context("display.width", 220, "display.max_colwidth", 90, "display.max_rows", 100):
        for Sp in ["C", "N", "O"]:
            Sub = Paths[(Paths.Species == Sp) & (Paths.Steps >= 1)].head(12)
            if len(Sub) == 0:
                continue
            print(f"\n== {Sp}: most followed paths (atoms, by temperature) ==")
            print(Sub[["Path", "N", "N873", "N973", "N1073", "N1273", "Initial"]].to_string(index=False, float_format=lambda V: f"{V:.2f}"))
            M = Markov[(Markov.Species == Sp) & (Markov.End == "Removed")].sort_values("Probability", ascending=False).head(6)
            if len(M):
                print(f"-- {Sp}: most probable routes to the gas (Markov, from branching probabilities) --")
                print(M[["Path", "Probability"]].to_string(index=False, float_format=lambda V: f"{V:.3f}"))
    print(f"DONE {StageName} -> {OutDir}")


if __name__ == "__main__":
    Main()
