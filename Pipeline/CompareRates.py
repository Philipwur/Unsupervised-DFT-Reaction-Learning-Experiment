"""Compare transition rates across compositions under one dictionary: for every
(Species, From, To) class present in more than one dataset, the rate per temperature
with its exact interval, the Arrhenius Ea with its bootstrap interval, and the ratio
of rates between datasets at matched temperature.

Usage (from Pipeline/):
    python CompareRates.py --tag Pooled --level family
    python CompareRates.py --tag Pooled --min-events 10

Outputs: Cache/Stage6_Kinetics/<tag>/CompareRates_<level>.csv (long) and a printed
summary of the classes with the largest composition effect.
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402


def BootstrapRatios(Args, TagOf, Classes, Reference, Draws):
    """Trajectory-stratified bootstrap of the mean log rate ratio (dataset vs reference):
    redraw the four cells of every (dataset, temperature) with replacement, recompute
    lambda from the resampled events and exposures, average the log ratio over the
    temperatures where both datasets have events. Adds LogRatio_<D>_Lower/_Upper
    (2.5/97.5 percentiles) and P_Faster_<D> (share of draws with ratio > 1)."""
    Rng = np.random.default_rng(Config.Seed)
    Cells, EvByCell, ExByCell = {}, {}, {}
    for D in Config.Datasets:
        Path = os.path.join(Config.CacheDir, "Stage6_Kinetics", TagOf(D), D, Args.level, "Episodes.parquet")
        if not os.path.exists(Path):
            continue
        Ep = pd.read_parquet(Path)
        Ep = Ep[Ep.StartPs < Args.horizon_ps]
        Cells[D] = {T: sorted(Ep[Ep.Temp == T].Traj.unique()) for T in Config.Temperatures}
        EvByCell[D] = Ep[Ep.Event == 1].groupby(["Species", "From", "To", "Temp", "Traj"]).size()
        ExByCell[D] = Ep.groupby(["Species", "From", "Temp", "Traj"]).DurationPs.sum()
    Idx = {(D, T): Rng.integers(0, len(Cells[D][T]), size=(Draws, len(Cells[D][T])))
           for D in Cells for T in Config.Temperatures if Cells[D][T]}
    Out = {}
    for D in Cells:
        if D == Reference:
            continue
        Lower, Upper, PFaster = [], [], []
        for (Sp, F, T) in Classes:
            Logs = []
            for Temp in Config.Temperatures:
                Vals = {}
                for Ds in (Reference, D):
                    if (Ds, Temp) not in Idx:
                        break
                    Tos = T if isinstance(T, tuple) else (T,)      # a tuple merges several destinations
                    N = np.array([sum(EvByCell[Ds].get((Sp, F, To, Temp, C), 0) for To in Tos) for C in Cells[Ds][Temp]], float)
                    E = np.array([ExByCell[Ds].get((Sp, F, Temp, C), 0.0) for C in Cells[Ds][Temp]], float)
                    NStar, EStar = N[Idx[(Ds, Temp)]].sum(axis=1), E[Idx[(Ds, Temp)]].sum(axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        Vals[Ds] = np.where((NStar > 0) & (EStar > 0), NStar / EStar, np.nan)
                if len(Vals) == 2:
                    Logs.append(np.log(Vals[D] / Vals[Reference]))
            if not Logs:
                Lower.append(np.nan), Upper.append(np.nan), PFaster.append(np.nan)
                continue
            Mean = np.nanmean(np.vstack(Logs), axis=0)
            Good = Mean[np.isfinite(Mean)]
            if len(Good) < 100:
                Lower.append(np.nan), Upper.append(np.nan), PFaster.append(np.nan)
                continue
            Lower.append(np.percentile(Good, 2.5)), Upper.append(np.percentile(Good, 97.5)), PFaster.append((Good > 0).mean())
        Out[f"LogRatio_{D}_Lower"] = Lower
        Out[f"LogRatio_{D}_Upper"] = Upper
        Out[f"P_Faster_{D}"] = PFaster
    return pd.DataFrame(Out, index=Classes)


def Main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--tag", default="Pooled")
    Parser.add_argument("--tag-pattern", default=None,
                        help="per-dataset tag, e.g. PerComp_{dataset}; overrides --tag")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--min-events", type=int, default=10)
    Parser.add_argument("--reference", default="ZrC")
    Parser.add_argument("--bootstrap", type=int, default=10000,
                        help="trajectory-stratified draws for the rate-ratio intervals (0 = off)")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Parser.add_argument("--merge", default="C:Lattice>Chain*,C:Lattice_O1>Chain*",
                        help="merged destination classes 'Sp:From>Prefix*' (events summed over every To with that prefix, "
                             "same exposure), written to CompareRatesMerged_<level>.csv with bootstrap intervals")
    Args = Parser.parse_args()
    OutTag = Args.tag_pattern.replace("_{dataset}", "").replace("{dataset}", "X") if Args.tag_pattern else Args.tag

    def TagOf(Dataset):
        return Args.tag_pattern.format(dataset=Dataset) if Args.tag_pattern else Args.tag

    Rates, Arr = [], []
    for D in Config.Datasets:
        Dir = os.path.join(Config.CacheDir, "Stage6_Kinetics", TagOf(D), D, Args.level)
        if not os.path.exists(os.path.join(Dir, "Rates.csv")):
            continue
        R = pd.read_csv(os.path.join(Dir, "Rates.csv"))
        R["Dataset"] = D
        Rates.append(R)
        A = pd.read_csv(os.path.join(Dir, "Arrhenius.csv"))
        A["Dataset"] = D
        Arr.append(A)
    Rates = pd.concat(Rates, ignore_index=True)
    Arr = pd.concat(Arr, ignore_index=True)
    OutDir = os.path.join(Config.CacheDir, "Stage6_Kinetics", OutTag)
    os.makedirs(OutDir, exist_ok=True)

    # Long table: one row per class x dataset x temperature.
    Long = Rates.merge(Arr[["Dataset", "Species", "From", "To", "TotalEvents", "Ea_eV", "R2",
                            "Ea_Lower", "Ea_Upper", "P_EaPositive"]].drop_duplicates(),
                       on=["Dataset", "Species", "From", "To"], how="left")
    Long.to_csv(os.path.join(OutDir, f"CompareRates_{Args.level}.csv"), index=False, float_format="%.5g")

    # Wide summary per class: Ea per dataset, total events per dataset, mean log rate ratio vs reference.
    Keys = ["Species", "From", "To"]
    Ea = Arr.pivot_table(index=Keys, columns="Dataset", values="Ea_eV")
    Ea.columns = [f"Ea_{C}" for C in Ea.columns]
    N = Arr.pivot_table(index=Keys, columns="Dataset", values="TotalEvents", fill_value=0)
    N.columns = [f"N_{C}" for C in N.columns]
    Lam = Rates.pivot_table(index=Keys + ["Temp"], columns="Dataset", values="Lambda")
    Ratio = {}
    for D in Config.Datasets:
        if D == Args.reference or D not in Lam.columns:
            continue
        Both = Lam[[Args.reference, D]].dropna()
        Ratio[f"LogRatio_{D}"] = np.log(Both[D] / Both[Args.reference]).groupby(level=Keys).mean()
    Summary = N.join(Ea)
    if Ratio:
        Summary = Summary.join(pd.DataFrame(Ratio))
    if Args.bootstrap > 0 and Ratio:
        Summary = Summary.join(BootstrapRatios(Args, TagOf, Summary.index, Args.reference, Args.bootstrap))
    Summary["TotalAll"] = N.sum(axis=1)
    Summary = Summary[Summary.TotalAll >= Args.min_events].sort_values("TotalAll", ascending=False)
    Summary.to_csv(os.path.join(OutDir, f"CompareRatesSummary_{Args.level}.csv"), float_format="%.3f")

    # Merged destinations: the hazard out of one state into every state with a given prefix
    # (e.g. every chain state), so a composition that reaches chains through another name
    # (chain C-N) is compared on the same footing. Point estimate from the episodes, interval
    # from the same trajectory-stratified bootstrap.
    Merged = [M for M in Args.merge.split(",") if M]
    if Merged:
        Eps = {}
        for D in Config.Datasets:
            Path = os.path.join(Config.CacheDir, "Stage6_Kinetics", TagOf(D), D, Args.level, "Episodes.parquet")
            if os.path.exists(Path):
                Ep = pd.read_parquet(Path)
                Eps[D] = Ep[Ep.StartPs < Args.horizon_ps]
        Classes, Rows = [], []
        for Spec in Merged:
            Sp, Rest = Spec.split(":")
            F, Prefix = Rest.split(">")
            Prefix = Prefix.rstrip("*")
            Tos = tuple(sorted({To for Ep in Eps.values()
                                for To in Ep[(Ep.Species == Sp) & (Ep.From == F) & (Ep.Event == 1)].To.unique()
                                if str(To).startswith(Prefix)}))
            Classes.append((Sp, F, Tos))
            Row = {"Species": Sp, "From": F, "To": "+".join(Tos)}
            Lam = {}
            for D, Ep in Eps.items():
                Sel = Ep[(Ep.Species == Sp) & (Ep.From == F)]
                Hit = Sel[(Sel.Event == 1) & Sel.To.isin(Tos)]
                Row[f"N_{D}"] = int(len(Hit))
                Lam[D] = (Hit.groupby("Temp").size() / Sel.groupby("Temp").DurationPs.sum()).dropna()
            for D in Eps:
                if D == Args.reference or Args.reference not in Lam:
                    continue
                Both = pd.concat([Lam[Args.reference].rename("Ref"), Lam[D].rename("Cmp")], axis=1).dropna()
                Row[f"LogRatio_{D}"] = float(np.log(Both.Cmp / Both.Ref).mean()) if len(Both) else np.nan
            Rows.append(Row)
        MergedTable = pd.DataFrame(Rows)
        if Args.bootstrap > 0 and len(Eps) > 1:
            Boot = BootstrapRatios(Args, TagOf, Classes, Args.reference, Args.bootstrap).reset_index(drop=True)
            MergedTable = pd.concat([MergedTable, Boot], axis=1)
        MergedTable.to_csv(os.path.join(OutDir, f"CompareRatesMerged_{Args.level}.csv"), index=False, float_format="%.3f")
        with pd.option_context("display.width", 250):
            print("\n== merged destinations ==")
            print(MergedTable.to_string(index=False, float_format=lambda V: f"{V:.2f}"))

    with pd.option_context("display.width", 250, "display.max_rows", 80):
        print(f"classes with >= {Args.min_events} events over all datasets: {len(Summary)}")
        Cols = [C for C in Summary.columns if C != "TotalAll"]
        print(Summary[Cols].head(45).to_string(float_format=lambda V: f"{V:.2f}"))
        print("\n== largest composition effects (mean log rate ratio vs reference, classes with N >= 20 in both) ==")
        for D in Config.Datasets:
            Col = f"LogRatio_{D}"
            if Col not in Summary.columns:
                continue
            Sub = Summary[(Summary[f"N_{Args.reference}"] >= 20) & (Summary[f"N_{D}"] >= 20)].dropna(subset=[Col])
            Order = Sub[Col].abs().sort_values(ascending=False).index
            print(f"\n{D} vs {Args.reference}:")
            print(Sub.loc[Order, [f"N_{Args.reference}", f"N_{D}", Col]].head(12).to_string(float_format=lambda V: f"{V:.2f}"))


if __name__ == "__main__":
    Main()
