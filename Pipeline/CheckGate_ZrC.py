"""Validation gate on ZrC: does the unsupervised state series reproduce the
Paper-1 carbon bookkeeping at the 140 ps horizon?

Three registers per temperature, summed over the four cells:
  Paper 1        published counts (0.8 fs frames, rule-based chain state, 0.2 ps persistence)
  Rule @ stride  the same rule labels evaluated on the Stage-4 50 fs samples + persistence
  Macro @ stride the GMM macro-states from Stage 5 timelines (+ persistence)
Chain = confirmed state at 140.0 ps starts with "Chain" (lattice carbons only, i.e.
carbons present in the first frame). Gas = lattice carbons removed from the box by
140.0 ps (identity tracker) versus the ledger count of carbon atoms in removed molecules.

Usage (from Pipeline/):
    python CheckGate_ZrC.py --tag ZrC [--horizon-ps 140]
"""

import os
import sys
import ast
import csv
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402
from Stage5_Events import ConfirmedTimeline    # noqa: E402

Paper1 = {  # Table 2 of the manuscript, gas carbons and chain carbons at 140 ps
    873: {"Gas": 31, "Chain": 35}, 973: {"Gas": 47, "Chain": 31},
    1073: {"Gas": 38, "Chain": 48}, 1273: {"Gas": 36, "Chain": 69},
}


def StateAt(Timeline, HorizonPs):
    State = Timeline[0][0]
    for S, _, Confirmed in Timeline:
        if Confirmed <= HorizonPs:
            State = S
    return State


def LedgerGasCarbons(Dataset, Temp, Sim, HorizonPs):
    N = 0
    with open(Config.RateAnalysisPath(Dataset, Temp, Sim), newline="") as Fh:
        for Row in csv.DictReader(Fh):
            Raw = (Row.get("Gas Removed") or "").strip()
            if not Raw or Raw == "[]" or float(Row["Time (fs)"]) / 1000.0 > HorizonPs:
                continue
            for Molecule in ast.literal_eval(Raw):
                N += sum(1 for A in Molecule if A == "C")
    return N


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Parser.add_argument("--persistence-ps", type=float, default=0.2)
    Args = Parser.parse_args()

    Rows = []
    for Dataset, Temp, Sim in Config.AllTrajectories(Args.dataset):
        Traj = Config.TrajectoryName(Temp, Sim)
        TlPath = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Dataset, Args.level, "Timelines", f"{Traj}.json")
        S4Path = os.path.join(Config.CacheDir, "Stage4_Classify", Args.tag, Dataset, f"{Traj}.npz")
        if not (os.path.exists(TlPath) and os.path.exists(S4Path)):
            print(f"  {Traj}: missing Stage 4/5 output, skipped")
            continue
        Tl = json.load(open(TlPath))
        FirstPs = min(A["FirstPs"] for A in Tl["Atoms"].values())
        LatticeC = {int(K): A for K, A in Tl["Atoms"].items()
                    if A["Species"] == "C" and A["FirstPs"] <= FirstPs + 1e-6}
        MacroChain = sum(StateAt(A["Timeline"], Args.horizon_ps).startswith("Chain") for A in LatticeC.values())
        MacroGas = sum(StateAt(A["Timeline"], Args.horizon_ps) == "Removed" for A in LatticeC.values())

        Z = np.load(S4Path)
        Species = np.array(Config.Species)[Z["SpeciesCode"]]
        D = pd.DataFrame({"TimeFs": Z["TimeFs"], "AtomId": Z["AtomId"], "Label": Z["RuleLabel"]})
        D = D[(Species == "C") & D.AtomId.isin(list(LatticeC))].sort_values(["AtomId", "TimeFs"])
        RuleChain = 0
        for _, G in D.groupby("AtomId", sort=False):
            TlRule = ConfirmedTimeline(G.TimeFs.to_numpy() / 1000.0, G.Label.to_numpy(), Args.persistence_ps)
            RuleChain += StateAt(TlRule, Args.horizon_ps) == "Chain"
        Rows.append({"Temp": Temp, "Traj": Traj, "NLatticeC": len(LatticeC),
                     "LedgerGas": LedgerGasCarbons(Dataset, Temp, Sim, Args.horizon_ps),
                     "TrackerGas": MacroGas, "RuleChain": RuleChain, "MacroChain": MacroChain})
    Per = pd.DataFrame(Rows)
    print(Per.to_string(index=False))
    Sum = Per.groupby("Temp")[["NLatticeC", "LedgerGas", "TrackerGas", "RuleChain", "MacroChain"]].sum()
    Sum["Paper1Gas"] = [Paper1[T]["Gas"] for T in Sum.index]
    Sum["Paper1Chain"] = [Paper1[T]["Chain"] for T in Sum.index]
    Sum = Sum[["NLatticeC", "Paper1Gas", "LedgerGas", "TrackerGas", "Paper1Chain", "RuleChain", "MacroChain"]]
    print(f"\nHorizon {Args.horizon_ps} ps, summed over cells:")
    print(Sum.to_string())
    OutDir = Config.StageCacheDir("Stage5_Events", os.path.join(Args.tag, Args.dataset, Args.level))
    Sum.to_csv(os.path.join(OutDir, "ValidationGate.csv"))
    Per.to_csv(os.path.join(OutDir, "ValidationGate_PerTrajectory.csv"), index=False)


if __name__ == "__main__":
    Main()
