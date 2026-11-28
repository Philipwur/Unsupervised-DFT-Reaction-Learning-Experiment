"""Reduction sensitivity sweep on ZrC: the PCA variance cut and the mixture seed.

For every variant the chain from clustering onward is rerun on the 16 ZrC trajectories
under its own tag (pooled PCA coordinates, ZrC mixture, family register with flicker
dropped and mixed components split), exactly like the production register PerComp_ZrC,
which serves as the reference:
    Pca90  PCs per element at the 90 % variance count (C 9, N 8, O 11, Zr 5)
    Pca99  50 stored components per element (the 99 % counts exceed the stored 50)
    SeedA / SeedB  default PCs, mixture fitted with a different random seed

Metrics: gate, components and purity per element, top-class counts against the
reference, headline barriers. Outputs Cache/Sensitivity/ReductionSweep/.

Usage (from Pipeline/):
    python SweepReduction.py            # run what is missing, then collect
    python SweepReduction.py --collect-only
"""

import os
import sys
import json
import argparse
import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config           # noqa: E402
import Stage5_Events    # noqa: E402  (FamilyName)

Variants = [
    {"Name": "Pca90", "Pcs": "C=9,N=8,O=11,Zr=5", "Seed": None},
    {"Name": "Pca99", "Pcs": "50", "Seed": None},
    {"Name": "SeedA", "Pcs": None, "Seed": 11111},
    {"Name": "SeedB", "Pcs": None, "Seed": 22222},
]
Dataset = "ZrC"
Level = "family__nofl"
Reference = "PerComp_ZrC"
Horizon = 140.0
HeadSteps = [("Zr", "Zr_carbide", "Zr_carbide_O1", "Zr_front_arrival"),
             ("O", "O2_ads", "O_scale", "O2_dissociation"),
             ("C", "Lattice", "Chain", "chain_formation"),
             ("C", "Lattice", "Lattice_O1", "first_O")]
OutDir = os.path.join(Config.CacheDir, "Sensitivity", "ReductionSweep")
os.makedirs(OutDir, exist_ok=True)


def Tag(V):
    return f"Sweep_{V['Name']}"


def Run(Args, V):
    Env = dict(os.environ)
    Env["PYTHONIOENCODING"] = "utf-8"
    if V.get("Seed"):
        Env["RD_SEED"] = str(V["Seed"])
    print("\n>>> " + " ".join(Args) + f"   [{V['Name']}]", flush=True)
    Result = subprocess.run([sys.executable] + Args, cwd=Config.PipelineDir, env=Env)
    if Result.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(Args)}")


def Done(Path):
    return os.path.exists(Path)


def RunVariant(V, Jobs):
    T = Tag(V)
    if not Done(os.path.join(Config.CacheDir, "Stage3_Cluster", T, "Clusters.csv")):
        Call = ["Stage3_Cluster.py", "--tag", "Pooled", "--fit-datasets", Dataset, "--out-tag", T]
        if V["Pcs"]:
            Call += ["--pcs", V["Pcs"]]
        Run(Call, V)
    Stage4Dir = os.path.join(Config.CacheDir, "Stage4_Classify", T, Dataset)
    if len([F for F in os.listdir(Stage4Dir) if F.endswith(".npz")] if os.path.isdir(Stage4Dir) else []) < 16:
        Run(["Stage4_Classify.py", "--tag", T, "--dataset", Dataset, "--jobs", str(Jobs)], V)
    if not Done(os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "Transitions.parquet")):
        Run(["Stage5_Events.py", "--tag", T, "--dataset", Dataset, "--level", "family", "--drop-flicker", "--out-suffix", "nofl"], V)
    if not Done(os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "ValidationGate.csv")):
        Run(["CheckGate_ZrC.py", "--tag", T, "--level", Level], V)
    if not Done(os.path.join(Config.CacheDir, "Stage6_Kinetics", T, Dataset, Level, "Arrhenius.csv")):
        Run(["Stage6_Kinetics.py", "--tag", T, "--dataset", Dataset, "--level", Level, "--bootstrap", "2000"], V)


def Collect(Name, T):
    Row = {"Variant": Name}
    ClustersPath = os.path.join(Config.CacheDir, "Stage3_Cluster", T, "Clusters.csv")
    if Done(ClustersPath):
        C = pd.read_csv(ClustersPath)
        for El, G in C.groupby("Element"):
            Row[f"Comp_{El}"] = len(G)
            Row[f"Purity_{El}"] = round(float((G.DominantFraction * G.N).sum() / G.N.sum()), 3)
            Fam = [Stage5_Events.FamilyName(El, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO) for R in G.itertuples()]
            Row[f"Families_{El}"] = len(set(Fam))
    GatePath = os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "ValidationGate.csv")
    if Done(GatePath):
        G = pd.read_csv(GatePath)
        Row["GateChain"] = "/".join(str(int(V)) for V in G.MacroChain)
        Row["GateChainAbsDiff"] = int(np.abs(G.MacroChain - G.Paper1Chain).sum())
        Row["GateGas"] = "/".join(str(int(V)) for V in G.TrackerGas)
    TransPath = os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "Transitions.parquet")
    Classes = None
    if Done(TransPath):
        Tr = pd.read_parquet(TransPath)
        Tr = Tr[Tr.OnsetPs <= Horizon]
        A = Tr[Tr.Species.isin(["C", "O"])]
        Classes = pd.Series(list(zip(A.Species, A.From, A.To))).value_counts()
        Row["TransitionsAnion"] = len(A)
        Row["TransitionsZr"] = int((Tr.Species == "Zr").sum())
        Row["AnionClasses5"] = int((Classes >= 5).sum())
    ArrPath = os.path.join(Config.CacheDir, "Stage6_Kinetics", T, Dataset, Level, "Arrhenius.csv")
    if Done(ArrPath):
        Arr = pd.read_csv(ArrPath)
        for Sp, F, To, Key in HeadSteps:
            H = Arr[(Arr.Species == Sp) & (Arr.From == F) & (Arr.To == To)]
            Row[f"Ea_{Key}"] = round(float(H.iloc[0].Ea_eV), 3) if len(H) and pd.notna(H.iloc[0].get("R2", np.nan)) else np.nan
            Row[f"R2_{Key}"] = round(float(H.iloc[0].R2), 2) if len(H) and pd.notna(H.iloc[0].get("R2", np.nan)) else np.nan
    return Row, Classes


def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--variants", default="", help="comma list of variant names (default: all)")
    Parser.add_argument("--jobs", type=int, default=6)
    Parser.add_argument("--collect-only", action="store_true")
    Args = Parser.parse_args()
    Wanted = [V for V in Variants if not Args.variants or V["Name"] in Args.variants.split(",")]

    if not Args.collect_only:
        for V in Wanted:
            RunVariant(V, Args.jobs)

    Rows, ClassTables = [], {}
    RefRow, RefClasses = Collect("reference (PerComp, K95)", Reference)
    Rows.append(RefRow)
    ClassTables["reference"] = RefClasses
    for V in Wanted:
        Row, Classes = Collect(V["Name"], Tag(V))
        Rows.append(Row)
        if Classes is not None:
            ClassTables[V["Name"]] = Classes
    Summary = pd.DataFrame(Rows)
    Summary.to_csv(os.path.join(OutDir, "Summary.csv"), index=False)

    Top = RefClasses[RefClasses >= 20].index
    CC = pd.DataFrame({N: [int(ClassTables[N].get(K, 0)) for K in Top] for N in ClassTables},
                      index=[f"{Sp}: {F} > {To}" for Sp, F, To in Top])
    CC["CV"] = (CC.std(axis=1) / CC.mean(axis=1).replace(0, np.nan)).round(2)
    CC.index.name = "Class"
    CC.to_csv(os.path.join(OutDir, "ClassCounts.csv"))

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(Summary.T.to_string())
        print()
        print(CC.to_string())


if __name__ == "__main__":
    Main()
