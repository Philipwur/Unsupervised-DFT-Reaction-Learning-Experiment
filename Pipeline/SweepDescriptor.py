"""Descriptor sensitivity sweep on ZrC: SOAP cutoff radius and Gaussian width.

For every setting the whole chain is rerun on the 16 ZrC trajectories under its own tag
(Stage 1 in Cache/Stage1_Soap__<name>/, Stages 2-6 under Sweep_<name>), with the ZrC-only
PCA, the ZrC mixture, the family register with flicker dropped and mixed components split.
The reference setting (r_cut 5.0, sigma 0.5) reuses the production Stage-1 cache and is
rerun from Stage 2 so every setting is compared on the same footing.

Metrics per setting: gate (chain and gas carbons vs Paper 1), K95 per element, components
per element and per family, purity, anion transitions and classes, the counts of the top
classes, and the barriers of four headline steps (the Zr front-arrival step is the
dictionary-sensitive one). Outputs in Cache/Sensitivity/DescriptorSweep/ and a note in
Notes/DescriptorSensitivity_20260829.md.

Usage (from Pipeline/, env Pymatgen; about an hour for the four settings):
    python SweepDescriptor.py                       # run everything that is missing, then collect
    python SweepDescriptor.py --settings r4.0,r6.5  # subset
    python SweepDescriptor.py --collect-only        # tables from what exists
"""

import os
import sys
import json
import argparse
import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Config           # noqa: E402
import Stage5_Events    # noqa: E402  (FamilyName)

Settings = [
    {"Name": "r4.0", "r_cut": 4.0, "sigma": 0.5},
    {"Name": "r5.0", "r_cut": 5.0, "sigma": 0.5},      # reference: production Stage-1 cache
    {"Name": "r6.5", "r_cut": 6.5, "sigma": 0.5},
    {"Name": "s0.35", "r_cut": 5.0, "sigma": 0.35},
]
Dataset = "ZrC"
Level = "family__nofl"
Horizon = 140.0
HeadSteps = [("Zr", "Zr_carbide", "Zr_carbide_O1", "Zr front arrival"),
             ("O", "O2_ads", "O_scale", "O2 dissociation"),
             ("C", "Lattice", "Chain", "lattice C joins a chain"),
             ("C", "Lattice", "Lattice_O1", "lattice C first O")]
OutDir = os.path.join(Config.CacheDir, "Sensitivity", "DescriptorSweep")
os.makedirs(OutDir, exist_ok=True)


def Tag(S):
    return f"Sweep_{S['Name']}"


def Variant(S):
    return "" if (S["r_cut"] == 5.0 and S["sigma"] == 0.5) else S["Name"]


def Env(S):
    E = dict(os.environ)
    E["RD_SOAP_RCUT"] = str(S["r_cut"])
    E["RD_SOAP_SIGMA"] = str(S["sigma"])
    E["RD_SOAP_VARIANT"] = Variant(S)
    E["PYTHONIOENCODING"] = "utf-8"
    return E


def Run(Args, S):
    print("\n>>> " + " ".join(Args) + f"   [r_cut {S['r_cut']}, sigma {S['sigma']}]", flush=True)
    Result = subprocess.run([sys.executable] + Args, cwd=Config.PipelineDir, env=Env(S))
    if Result.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(Args)}")


def Done(Path):
    return os.path.exists(Path)


def RunSetting(S, Jobs):
    T = Tag(S)
    Stage1Dir = os.path.join(Config.CacheDir, "Stage1_Soap" + (f"__{Variant(S)}" if Variant(S) else ""), Dataset)
    if len([F for F in os.listdir(Stage1Dir)] if os.path.isdir(Stage1Dir) else []) < 16:
        Run(["Stage1_Soap.py", "--dataset", Dataset, "--jobs", str(Jobs)], S)
    if not Done(os.path.join(Config.CacheDir, "Stage2_Pca", T, "Scores.npz")):
        Run(["Stage2_Pca.py", "--datasets", Dataset, "--tag", T], S)
    if not Done(os.path.join(Config.CacheDir, "Stage3_Cluster", T, "Clusters.csv")):
        Run(["Stage3_Cluster.py", "--tag", T], S)
    Stage4Dir = os.path.join(Config.CacheDir, "Stage4_Classify", T, Dataset)
    if len([F for F in os.listdir(Stage4Dir) if F.endswith(".npz")] if os.path.isdir(Stage4Dir) else []) < 16:
        Run(["Stage4_Classify.py", "--tag", T, "--dataset", Dataset, "--jobs", str(Jobs)], S)
    if not Done(os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "Transitions.parquet")):
        Run(["Stage5_Events.py", "--tag", T, "--dataset", Dataset, "--level", "family", "--drop-flicker", "--out-suffix", "nofl"], S)
    if not Done(os.path.join(Config.CacheDir, "Stage5_Events", T, Dataset, Level, "ValidationGate.csv")):
        Run(["CheckGate_ZrC.py", "--tag", T, "--level", Level], S)
    if not Done(os.path.join(Config.CacheDir, "Stage6_Kinetics", T, Dataset, Level, "Arrhenius.csv")):
        Run(["Stage6_Kinetics.py", "--tag", T, "--dataset", Dataset, "--level", Level, "--bootstrap", "2000"], S)


# ------------------------------------------------------------------ metrics ---
def Collect(S):
    T = Tag(S)
    Row = {"Setting": S["Name"], "r_cut": S["r_cut"], "sigma": S["sigma"]}
    Stage1Dir = os.path.join(Config.CacheDir, "Stage1_Soap" + (f"__{Variant(S)}" if Variant(S) else ""), Dataset)
    Metas = []
    for F in sorted(os.listdir(Stage1Dir)) if os.path.isdir(Stage1Dir) else []:
        if F.endswith(".npz"):
            Metas.append(json.loads(str(np.load(os.path.join(Stage1Dir, F))["Meta"])))
    if Metas:
        Row["NFeat"] = Metas[0]["NFeat"]
        Row["Stage1WallS"] = round(float(np.mean([M["WallSeconds"] for M in Metas])), 1)
    SummaryPath = os.path.join(Config.CacheDir, "Stage2_Pca", T, "Summary.json")
    if Done(SummaryPath):
        for E in json.load(open(SummaryPath))["Elements"]:
            Row[f"K95_{E['Element']}"] = E["K95"]
    ClustersPath = os.path.join(Config.CacheDir, "Stage3_Cluster", T, "Clusters.csv")
    if Done(ClustersPath):
        C = pd.read_csv(ClustersPath)
        for El, G in C.groupby("Element"):
            Row[f"Comp_{El}"] = len(G)
            Row[f"Purity_{El}"] = round(float((G.DominantFraction * G.N).sum() / G.N.sum()), 3)
            Fam = [Stage5_Events.FamilyName(El, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO) for R in G.itertuples()]
            Row[f"Families_{El}"] = len(set(Fam))
            Row[f"MaxPerFamily_{El}"] = int(pd.Series(Fam).value_counts().iloc[0])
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
        Row["TransitionsAll"] = len(Tr)
        Row["TransitionsAnion"] = len(A)
        Row["TransitionsZr"] = int((Tr.Species == "Zr").sum())
        Row["AnionClasses5"] = int((Classes >= 5).sum())
        Row["AnionReversed"] = round(float(A.Reversed.mean()), 3)
    ArrPath = os.path.join(Config.CacheDir, "Stage6_Kinetics", T, Dataset, Level, "Arrhenius.csv")
    if Done(ArrPath):
        Arr = pd.read_csv(ArrPath)
        for Sp, F, To, Label in HeadSteps:
            H = Arr[(Arr.Species == Sp) & (Arr.From == F) & (Arr.To == To)]
            Key = Label.replace(" ", "_")
            if len(H) and pd.notna(H.iloc[0].get("R2", np.nan)):
                Row[f"Ea_{Key}"] = round(float(H.iloc[0].Ea_eV), 3)
                Row[f"R2_{Key}"] = round(float(H.iloc[0].R2), 2)
                Row[f"N_{Key}"] = int(H.iloc[0].TotalEvents)
            else:
                Row[f"Ea_{Key}"] = np.nan
                Row[f"R2_{Key}"] = np.nan
                Row[f"N_{Key}"] = int(H.iloc[0].TotalEvents) if len(H) else 0
    return Row, Classes


def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--settings", default="", help="comma list of setting names (default: all)")
    Parser.add_argument("--jobs", type=int, default=6)
    Parser.add_argument("--collect-only", action="store_true")
    Args = Parser.parse_args()
    Wanted = [S for S in Settings if not Args.settings or S["Name"] in Args.settings.split(",")]

    if not Args.collect_only:
        for S in Wanted:
            RunSetting(S, Args.jobs)

    Rows, ClassTables = [], {}
    for S in Wanted:
        Row, Classes = Collect(S)
        Rows.append(Row)
        if Classes is not None:
            ClassTables[S["Name"]] = Classes
    Summary = pd.DataFrame(Rows)
    Summary.to_csv(os.path.join(OutDir, "Summary.csv"), index=False)

    ClassCounts = None
    if "r5.0" in ClassTables:
        Top = ClassTables["r5.0"][ClassTables["r5.0"] >= 20].index
        ClassCounts = pd.DataFrame({N: [int(ClassTables[N].get(K, 0)) for K in Top] for N in ClassTables},
                                   index=[f"{Sp}: {F} > {To}" for Sp, F, To in Top])
        Cols = [C for C in ClassCounts.columns]
        ClassCounts["CV"] = (ClassCounts[Cols].std(axis=1) / ClassCounts[Cols].mean(axis=1).replace(0, np.nan)).round(2)
        ClassCounts.index.name = "Class"
        ClassCounts.to_csv(os.path.join(OutDir, "ClassCounts.csv"))

    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(Summary.T.to_string())
        if ClassCounts is not None:
            print()
            print(ClassCounts.to_string())

    # Note for Notes/: tables plus a reading written from the numbers.
    Lines = ["# Descriptor sensitivity on ZrC (2026-08-29)", "",
             "SOAP cutoff radius and Gaussian width varied; everything else as in the production register "
             "(ZrC-only PCA, ZrC mixture, family register, flicker dropped, mixed components split, 140 ps). "
             "Generated by `Pipeline/SweepDescriptor.py`; data in `Cache/Sensitivity/DescriptorSweep/`.", ""]
    Show = ["Setting", "r_cut", "sigma", "NFeat", "Stage1WallS", "K95_C", "K95_O", "K95_Zr", "Comp_C", "Comp_O", "Comp_Zr",
            "Purity_C", "Purity_O", "Purity_Zr", "Families_C", "MaxPerFamily_C", "MaxPerFamily_Zr",
            "GateChain", "GateChainAbsDiff", "GateGas", "TransitionsAnion", "TransitionsZr", "AnionClasses5", "AnionReversed"]
    Show = [C for C in Show if C in Summary.columns]
    Lines += ["## Settings, dictionaries and gate", "", "| " + " | ".join(Show) + " |", "|" + "---|" * len(Show)]
    for R in Summary.itertuples(index=False):
        Lines.append("| " + " | ".join(str(getattr(R, C)) for C in Show) + " |")
    EaCols = [C for C in Summary.columns if C.startswith("Ea_") or C.startswith("R2_") or C.startswith("N_")]
    if EaCols:
        Lines += ["", "## Headline barriers (eV, four-temperature fit; R2; events)", "",
                  "| Setting | " + " | ".join(EaCols) + " |", "|" + "---|" * (len(EaCols) + 1)]
        for R in Summary.itertuples(index=False):
            Lines.append(f"| {R.Setting} | " + " | ".join(str(getattr(R, C)) for C in EaCols) + " |")
    if ClassCounts is not None:
        Lines += ["", "## Counts of the reference's classes with >= 20 events under every setting", "",
                  "| Class | " + " | ".join(ClassCounts.columns) + " |", "|" + "---|" * (len(ClassCounts.columns) + 1)]
        for Cls, R in ClassCounts.iterrows():
            Lines.append(f"| {Cls} | " + " | ".join(str(V) for V in R.tolist()) + " |")
    with open(os.path.join(Config.ProjectDir, "Notes", "DescriptorSensitivity_20260829.md"), "w", encoding="utf-8") as Fh:
        Fh.write("\n".join(Lines) + "\n")
    print("\nwrote", OutDir, "and Notes/DescriptorSensitivity_20260829.md")


if __name__ == "__main__":
    Main()
