"""Stage 6: transition rates between discovered states, Paper-1 estimator.

Subjects are episodes: an atom's confirmed residence in state S, from its confirmed
entry (or the first frame) to the confirmed entry into the next state (the event) or
to the horizon (censored). Cause-specific rates
    lambda(S -> S') = n(S -> S') / sum of episode durations in S
with the exact chi-square 95 % interval [chi2_0.025(2d) / 2T, chi2_0.975(2d) / 2T]
(SurvivalAnalysis.FitExponentialRate, Paper 1). Four cells per temperature are pooled.
Arrhenius: OLS of ln lambda on 1/(k_B T) over the temperatures with at least
--min-events events; E_a in eV. No bootstrap yet.

Usage (from Pipeline/):
    python Stage6_Kinetics.py --tag ZrC --dataset ZrC --horizon-ps 140

Inputs : Cache/Stage5_Events/<tag>/<dataset>/Timelines/<traj>.json
Outputs: Cache/Stage6_Kinetics/<tag>/<dataset>/
    Episodes.parquet     one row per episode
    Rates.csv            Species, From, To, Temp, Events, ExposurePs, Lambda, Lower, Upper
    Occupancy.csv        mean number of atoms per state per temperature (exposure / cells / horizon)
    Arrhenius.csv        per transition class: Ea_eV, R2, NTemps, events per temperature
Figures: Figures/Stage6_Kinetics/<tag>/<dataset>/Arrhenius_Top.png
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config      # noqa: E402
import Plotting    # noqa: E402

StageName = "Stage6_Kinetics"
BoltzmannEv = 8.617333e-5


def Episodes(Tag, Dataset, Level, HorizonPs):
    Rows = []
    TlDir = os.path.join(Config.CacheDir, "Stage5_Events", Tag, Dataset, Level, "Timelines")
    for Temp in Config.Temperatures:
        for Sim in Config.SimIndices:
            Traj = Config.TrajectoryName(Temp, Sim)
            Path = os.path.join(TlDir, f"{Traj}.json")
            if not os.path.exists(Path):
                continue
            Tl = json.load(open(Path))
            End = min(HorizonPs, Tl["LastTimePs"])
            for AtomId, A in Tl["Atoms"].items():
                Entries = A["Timeline"]
                for K, (State, Onset, Confirmed) in enumerate(Entries):
                    if State == "Removed":
                        continue
                    Start = max(Confirmed, A["FirstPs"]) if K > 0 else A["FirstPs"]
                    if Start >= End:
                        break
                    if K + 1 < len(Entries) and Entries[K + 1][2] <= End:
                        Stop, To, Event = Entries[K + 1][2], Entries[K + 1][0], 1
                    else:
                        Stop, To, Event = End, "", 0
                    Rows.append({"Dataset": Dataset, "Traj": Traj, "Temp": Temp, "AtomId": int(AtomId),
                                 "Species": A["Species"], "From": State, "To": To, "StartPs": Start,
                                 "StopPs": Stop, "DurationPs": Stop - Start, "Event": Event})
    return pd.DataFrame(Rows)


def RateTable(Ep):
    Exposure = Ep.groupby(["Species", "From", "Temp"]).DurationPs.sum().rename("ExposurePs")
    Events = Ep[Ep.Event == 1].groupby(["Species", "From", "To", "Temp"]).size().rename("Events")
    Rates = Events.reset_index().merge(Exposure.reset_index(), on=["Species", "From", "Temp"])
    Rates["Lambda"] = Rates.Events / Rates.ExposurePs
    Rates["Lower"] = chi2.ppf(0.025, 2 * Rates.Events) / (2 * Rates.ExposurePs)
    Rates["Upper"] = chi2.ppf(0.975, 2 * Rates.Events) / (2 * Rates.ExposurePs)
    return Rates.sort_values(["Species", "From", "To", "Temp"])


def ArrheniusTable(Rates, MinEvents):
    Rows = []
    for (Sp, From, To), G in Rates.groupby(["Species", "From", "To"]):
        Use = G[G.Events >= MinEvents]
        Row = {"Species": Sp, "From": From, "To": To, "TotalEvents": int(G.Events.sum()),
               "NTemps": len(Use)}
        for T in Config.Temperatures:
            Hit = G[G.Temp == T]
            Row[f"N{T}"] = int(Hit.Events.iloc[0]) if len(Hit) else 0
        if len(Use) >= 3:
            X = 1.0 / (BoltzmannEv * Use.Temp.to_numpy(dtype=float))
            Y = np.log(Use.Lambda.to_numpy())
            Slope, Intercept = np.polyfit(X, Y, 1)
            Pred = Slope * X + Intercept
            R2 = 1 - np.sum((Y - Pred) ** 2) / max(np.sum((Y - Y.mean()) ** 2), 1e-12)
            Row.update({"Ea_eV": -Slope, "LnPrefactor": Intercept, "R2": R2})
        Rows.append(Row)
    return pd.DataFrame(Rows).sort_values("TotalEvents", ascending=False)


def BootstrapArrhenius(Ep, Arr, MinEvents, Draws, Seed):
    """Trajectory-stratified bootstrap (Paper 1 style): redraw the cells of every
    temperature with replacement, recompute lambda(T) from the resampled event counts
    and exposures, refit the Arrhenius slope. Adds Ea_SD, Ea_Lower, Ea_Upper (2.5/97.5
    percentiles), P_EaPositive and ValidDraws (draws with events at >= 3 temperatures)."""
    Rng = np.random.default_rng(Seed)
    Cells = {T: sorted(Ep[Ep.Temp == T].Traj.unique()) for T in Config.Temperatures}
    Idx = {T: Rng.integers(0, len(Cells[T]), size=(Draws, len(Cells[T]))) for T in Cells if Cells[T]}
    ExposureByCell = Ep.groupby(["Species", "From", "Temp", "Traj"]).DurationPs.sum()
    EventsByCell = Ep[Ep.Event == 1].groupby(["Species", "From", "To", "Temp", "Traj"]).size()
    Out = []
    for R in Arr.itertuples():
        Lams = []
        Temps = []
        for T in Config.Temperatures:
            if T not in Idx:
                continue
            N = np.array([EventsByCell.get((R.Species, R.From, R.To, T, C), 0) for C in Cells[T]], float)
            E = np.array([ExposureByCell.get((R.Species, R.From, T, C), 0.0) for C in Cells[T]], float)
            NStar = N[Idx[T]].sum(axis=1)
            EStar = E[Idx[T]].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                Lams.append(np.where((NStar >= MinEvents) & (EStar > 0), NStar / EStar, np.nan))
            Temps.append(T)
        if len(Temps) < 3:
            Out.append({})
            continue
        L = np.vstack(Lams).T                              # (Draws, NTemps)
        X = 1.0 / (BoltzmannEv * np.array(Temps, float))
        Valid = np.isfinite(L).sum(axis=1) >= 3
        Ea = np.full(Draws, np.nan)
        for D in np.flatnonzero(Valid):
            M = np.isfinite(L[D])
            Slope = np.polyfit(X[M], np.log(L[D, M]), 1)[0]
            Ea[D] = -Slope
        Good = Ea[np.isfinite(Ea)]
        if len(Good) < 100:
            Out.append({"ValidDraws": int(len(Good))})
            continue
        Out.append({"Ea_SD": float(Good.std()), "Ea_Lower": float(np.percentile(Good, 2.5)),
                    "Ea_Upper": float(np.percentile(Good, 97.5)),
                    "P_EaPositive": float((Good > 0).mean()), "ValidDraws": int(len(Good))})
    return pd.concat([Arr.reset_index(drop=True), pd.DataFrame(Out)], axis=1)


def ArrheniusFigure(Rates, Arr, Path, Top=12):
    import matplotlib.pyplot as plt
    Classes = Arr[Arr.NTemps >= 3].head(Top)
    if len(Classes) == 0:
        return
    NCols = 3
    NRows = int(np.ceil(len(Classes) / NCols))
    Fig, Axes = plt.subplots(NRows, NCols, figsize=(4.2 * NCols, 3.1 * NRows), squeeze=False)
    for Ax in Axes.ravel():
        Ax.axis("off")
    for K, R in enumerate(Classes.itertuples()):
        Ax = Axes.ravel()[K]
        Ax.axis("on")
        G = Rates[(Rates.Species == R.Species) & (Rates.From == R.From) & (Rates.To == R.To)]
        X = 1000.0 / G.Temp.to_numpy(dtype=float)
        Ax.errorbar(X, G.Lambda, yerr=[G.Lambda - G.Lower, G.Upper - G.Lambda], fmt="o",
                    color=Plotting.Series[0], markersize=5, capsize=2, linewidth=1.2)
        Xs = np.linspace(X.min(), X.max(), 20)
        Ys = np.exp(R.LnPrefactor - R.Ea_eV / (BoltzmannEv * (1000.0 / Xs)))
        Ax.plot(Xs, Ys, color=Plotting.Series[0], linewidth=1.2)
        Ax.set_yscale("log")
        Ax.set_xlabel("1000 / T (1/K)")
        Ax.set_ylabel("rate (1/ps)")
        Ax.set_title(f"{R.Species}: {R.From} > {R.To}\nEa {R.Ea_eV:.2f} eV, R2 {R.R2:.2f}, n {R.TotalEvents}",
                     loc="left", fontsize=8)
    Fig.tight_layout()
    Plotting.SavePng(Fig, Path)


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Parser.add_argument("--min-events", type=int, default=3)
    Parser.add_argument("--bootstrap", type=int, default=10000,
                        help="trajectory-stratified bootstrap draws for Ea (0 = off)")
    Args = Parser.parse_args()

    OutDir = Config.StageCacheDir(StageName, os.path.join(Args.tag, Args.dataset, Args.level))
    FigDir = os.path.join(Config.FiguresDir, StageName, Args.tag, Args.dataset, Args.level)
    Ep = Episodes(Args.tag, Args.dataset, Args.level, Args.horizon_ps)
    Ep.to_parquet(os.path.join(OutDir, "Episodes.parquet"), index=False)
    Rates = RateTable(Ep)
    Rates.to_csv(os.path.join(OutDir, "Rates.csv"), index=False, float_format="%.6g")
    NCells = Ep.groupby("Temp").Traj.nunique()
    Occ = Ep.groupby(["Species", "From", "Temp"]).DurationPs.sum().reset_index()
    Occ["MeanAtoms"] = Occ.DurationPs / (Occ.Temp.map(NCells) * Args.horizon_ps)
    Occ.pivot_table(index=["Species", "From"], columns="Temp", values="MeanAtoms").to_csv(
        os.path.join(OutDir, "Occupancy.csv"), float_format="%.3f")
    Arr = ArrheniusTable(Rates, Args.min_events)
    if Args.bootstrap > 0:
        Arr = BootstrapArrhenius(Ep, Arr, Args.min_events, Args.bootstrap, Config.Seed)
    Arr.to_csv(os.path.join(OutDir, "Arrhenius.csv"), index=False, float_format="%.4g")
    ArrheniusFigure(Rates, Arr, os.path.join(FigDir, "Arrhenius_Top.png"))

    print(f"{len(Ep)} episodes, {int(Ep.Event.sum())} events, {len(Rates)} (class, T) rates, "
          f"{int((Arr.NTemps >= 3).sum())} classes with >= 3 temperatures, "
          f"bootstrap {Args.bootstrap} draws (seed {Config.Seed})")
    Show = ["Species", "From", "To", "TotalEvents", "N873", "N973", "N1073", "N1273", "Ea_eV", "R2"]
    if Args.bootstrap > 0:
        Show += ["Ea_Lower", "Ea_Upper", "P_EaPositive"]
    with pd.option_context("display.width", 250, "display.max_rows", 80):
        print(Arr[Show].head(40).to_string(index=False, float_format=lambda V: f"{V:.2f}"))
    print(f"DONE {StageName} -> {OutDir}")


if __name__ == "__main__":
    Main()
