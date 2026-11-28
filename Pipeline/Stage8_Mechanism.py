"""Stage 8: events, paths and rates -> reaction chains a chemist can read.

1. Every event signature is rendered as a balanced equation. Left side = the From
   states of the atoms in the event, right side = their To states; an oxygen bonded to
   a carbon (O_onC) is absorbed into that carbon's term; atoms removed together in one
   event are one gas molecule (C + O = CO, C + 2 O = CO2, N + O = NO, ...); oxygens
   implied by a state name but absent from the event are written as a bare O so the
   atoms balance.
2. Every atom's path (ordered confirmed states, Stage 7) is joined to the events along
   it, so the partner atoms of each step come along; the most common event chain per
   path is reported.
3. The Markov routes of Stage 7 (lattice -> gas, lattice -> chain) are annotated step
   by step with the dominant event signature, its equation, the class's event count,
   rate per temperature and barrier: the route as a reaction chain.

Usage (from Pipeline/):
    python Stage8_Mechanism.py --tag PerComp_ZrC --dataset ZrC --level family__nofl

Inputs : Cache/Stage5_Events/<tag>/<dataset>/<level>/{Transitions,Events}.parquet
         Cache/Stage6_Kinetics/<tag>/<dataset>/<level>/{Rates,Arrhenius}.csv
         Cache/Stage7_Pathways/<tag>/<dataset>/<level>/{Paths,MarkovPaths,Branching}.csv
Outputs: Cache/Stage8_Mechanism/<tag>/<dataset>/<level>/
    Equations.csv   one row per event signature: equation (plain and LaTeX), counts per temperature
    Chains.csv      one row per atom path: atoms following it, most common event chain, its equations
    Routes.csv      one row per Markov route: probability, atoms following, steps as JSON
    Network.json    edges = transition classes with events, rates, barrier, dominant signature, equation
    Mechanism.md    the routes written out as numbered reaction chains
"""

import os
import re
import sys
import json
import time
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config   # noqa: E402

StageName = "Stage8_Mechanism"

# --------------------------------------------------------------- terms ---
# (plain, LaTeX) for the anion family states. O counts are read from the "_O<n>" suffix.
# Plain terms use the words of the state maps; LaTeX terms are for the manuscript.
BaseTerms = {
    ("C", "Lattice"): ("lattice C", r"\mathrm{C_{latt}}"),
    ("C", "Chain"): ("chain C", r"\mathrm{C_{chain}}"),
    ("C", "Displaced"): ("displaced C", r"\mathrm{C_{disp}}"),
    ("N", "Lattice"): ("lattice N", r"\mathrm{N_{latt}}"),
    ("N", "Chain"): ("chain N", r"\mathrm{N_{chain}}"),
    ("N", "Displaced"): ("displaced N", r"\mathrm{N_{disp}}"),
}
OSuffix = {0: ("", ""), 1: ("(O)", r"(O)"), 2: ("(O)₂", r"(O)_2"), 3: ("(O)₃", r"(O)_3")}
OxygenTerms = {
    "O_scale": ("scale O", r"\mathrm{O_{scale}}"),
    "O_onC": ("O on C", r"\mathrm{O{-}C}"),
    "O_onC_Zr": ("O on C", r"\mathrm{O{-}C}"),
    "O_free": ("free O", r"\mathrm{O(g)}"),
}
PairTerms = {"O2_gas": (("O₂(g)", r"\mathrm{O_2(g)}"), ("O from gas O₂", r"\mathrm{O(O_2,g)}")),
             "O2_ads": (("adsorbed O₂", r"\mathrm{O_2{\cdot}Zr}"), ("O from adsorbed O₂", r"\mathrm{O(O_2{\cdot}Zr)}"))}
PairTermC = ("chain C(N)", r"\mathrm{C_{chain}}(N)")
PairTermN = ("chain N(C)", r"\mathrm{N_{chain}}(C)")
PairMerged = ("C–N pair in the chain", r"\mathrm{C_{chain}{-}N_{chain}}")


def SplitState(State):
    """('Lattice', partner text, O count) from a family state like 'Chain_N1_O2'."""
    Base = State.split("_")[0]
    OMatch = re.search(r"_O(\d)", State)
    O = int(OMatch.group(1)) if OMatch else 0
    Partner = ""
    PMatch = re.search(r"_([CN])(\d)", State)
    if PMatch:
        El, N = PMatch.group(1), int(PMatch.group(2))
        Partner = f"({El})" + ("₂" if N == 2 else "") if N > 1 else f"–{El}"
    return Base, Partner, O, PMatch


def AnionTerm(Species, State):
    """(plain, latex, O count) for a C or N state."""
    Base, Partner, O, PMatch = SplitState(State)
    Plain, Tex = BaseTerms.get((Species, Base), (f"{Species}_{Base.lower()}", rf"\mathrm{{{Species}_{{{Base.lower()}}}}}"))
    if PMatch:
        El, N = PMatch.group(1), int(PMatch.group(2))
        if Species == "N" and El == "C":
            Plain, Tex = PairTermN                                  # nitrogen bonded to a chain carbon
        elif Species == "C" and El == "N" and N == 1:
            Plain, Tex = PairTermC
        elif N == 1:
            Plain, Tex = Plain + f"({El})", Tex + rf"({El})"
        else:
            Plain, Tex = Plain + f"({El})₂", Tex + rf"({El})_2"
    if O:
        Plain, Tex = Plain + OSuffix[O][0], Tex + OSuffix[O][1]
    return Plain, Tex, O


def Molecule(Counts):
    """Gas molecule from the element counts of atoms removed together in one event."""
    C, N, O = Counts.get("C", 0), Counts.get("N", 0), Counts.get("O", 0)
    if C == 1 and N == 0 and O == 1:
        return "CO(g)", r"\mathrm{CO(g)}"
    if C == 1 and N == 0 and O == 2:
        return "CO₂(g)", r"\mathrm{CO_2(g)}"
    if C == 0 and N == 1 and O == 1:
        return "NO(g)", r"\mathrm{NO(g)}"
    if C == 0 and N == 2 and O == 0:
        return "N₂(g)", r"\mathrm{N_2(g)}"
    if C == 0 and N == 0 and O == 2:
        return "O₂(g)", r"\mathrm{O_2(g)}"
    if C == 1 and N == 1 and O == 0:
        return "CN(g)", r"\mathrm{CN(g)}"
    if C == 0 and N == 0 and O == 1:
        return "O(g)", r"\mathrm{O(g)}"
    if C >= 1 and O >= C and N == 0 and O <= 2 * C:
        return f"{C} CO(g) + {O - C} O", rf"{C}\,\mathrm{{CO(g)}} + {O - C}\,\mathrm{{O}}"
    Formula = "".join(f"{El}{Counts[El] if Counts[El] > 1 else ''}" for El in ("C", "N", "O") if Counts.get(El, 0))
    return f"{Formula}(g)", rf"\mathrm{{{Formula}(g)}}"


def Side(Atoms, Which):
    """Terms and element totals of one side of an event. Atoms: list of (Species, From, To)."""
    Terms = Counter()
    Elements = Counter()
    Capacity = 0
    Removed = Counter()
    Oxygens = []
    for Sp, F, T in Atoms:
        S = F if Which == "From" else T
        if S == "Removed":
            Removed[Sp] += 1
            continue
        if Sp in ("C", "N"):
            Plain, Tex, O = AnionTerm(Sp, S)
            Terms[(Plain, Tex)] += 1
            Elements[Sp] += 1
            Elements["O"] += O
            Capacity += O
        elif Sp == "O":
            Oxygens.append(S)
    Absorbed = 0
    Pairs = Counter()
    for S in Oxygens:
        if S in ("O_onC", "O_onC_Zr") and Absorbed < Capacity:
            Absorbed += 1               # already counted inside the carbon's term
            continue
        if S in PairTerms:
            Pairs[S] += 1
            continue
        Terms[OxygenTerms.get(S, (f"O_{S}", rf"\mathrm{{O_{{{S}}}}}"))] += 1
        Elements["O"] += 1
    for S, N in Pairs.items():
        Pair, Single = PairTerms[S]
        Terms[Pair] += N // 2
        Terms[Single] += N % 2
        Elements["O"] += N
    if Removed:
        Terms[Molecule(Removed)] += 1
        for El, N in Removed.items():
            Elements[El] += N
    return Terms, Elements


def Render(Terms):
    Items = [(K, N) for K, N in Terms.items() if N > 0]
    Plain = " + ".join((f"{N} {P}" if N > 1 else P) for (P, _), N in Items)
    Tex = " + ".join((f"{N}\\,{T}" if N > 1 else T) for (_, T), N in Items)
    return Plain, Tex


def Equation(Signature):
    """Balanced equation (plain, LaTeX) for an event signature like 'C:Lattice_O2>Removed + O:O_onC>Removed'."""
    Atoms = []
    for Item in Signature.split(" + "):
        if ":" not in Item or ">" not in Item:
            return "", ""
        Sp, Rest = Item.split(":", 1)
        F, T = Rest.split(">", 1)
        Atoms.append((Sp, F, T))
    Left, LeftEl = Side(Atoms, "From")
    Right, RightEl = Side(Atoms, "To")
    # Oxygens implied by a state name on one side only are written out so the atoms balance.
    Diff = LeftEl["O"] - RightEl["O"]
    if Diff > 0:
        Right[("O", r"\mathrm{O}")] += Diff
    elif Diff < 0:
        Left[("O", r"\mathrm{O}")] += -Diff
    for El in ("C", "N"):
        D = LeftEl[El] - RightEl[El]
        if D > 0:
            Right[(El, rf"\mathrm{{{El}}}")] += D
        elif D < 0:
            Left[(El, rf"\mathrm{{{El}}}")] += -D
    # A carbon and a nitrogen that bonded to each other in this event are one pair, not two terms.
    for Terms in (Left, Right):
        K = min(Terms.get(PairTermC, 0), Terms.get(PairTermN, 0))
        if K:
            Terms[PairTermC] -= K
            Terms[PairTermN] -= K
            Terms[PairMerged] += K
    LP, LT = Render(Left)
    RP, RT = Render(Right)
    return f"{LP} → {RP}", f"{LT} \\rightarrow {RT}"


# ------------------------------------------------------------------ main ---
def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family__nofl")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Parser.add_argument("--min-events", type=int, default=5, help="signatures with fewer events are not listed")
    Parser.add_argument("--routes-per-end", type=int, default=3)
    Args = Parser.parse_args()
    T0 = time.perf_counter()

    EvDir = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Args.dataset, Args.level)
    KinDir = os.path.join(Config.CacheDir, "Stage6_Kinetics", Args.tag, Args.dataset, Args.level)
    PathDir = os.path.join(Config.CacheDir, "Stage7_Pathways", Args.tag, Args.dataset, Args.level)
    OutDir = Config.StageCacheDir(StageName, os.path.join(Args.tag, Args.dataset, Args.level))
    Trans = pd.read_parquet(os.path.join(EvDir, "Transitions.parquet"))
    Events = pd.read_parquet(os.path.join(EvDir, "Events.parquet"))
    Rates = pd.read_csv(os.path.join(KinDir, "Rates.csv"))
    Arr = pd.read_csv(os.path.join(KinDir, "Arrhenius.csv"))
    Paths = pd.read_csv(os.path.join(PathDir, "Paths.csv"))
    Markov = pd.read_csv(os.path.join(PathDir, "MarkovPaths.csv"))
    Trans = Trans[Trans.OnsetPs <= Args.horizon_ps]
    Events = Events[Events.OnsetPs <= Args.horizon_ps]
    SigOf = dict(zip(Events.EventKey, Events.Signature))

    # 1. Equations per signature.
    Rows = []
    for Sig, G in Events.groupby("Signature"):
        if Sig == "(Zr only)" or len(G) < Args.min_events:
            continue
        Plain, Tex = Equation(Sig)
        Row = {"Signature": Sig, "Equation": Plain, "Latex": Tex, "N": len(G), "MeanAtoms": round(float(G.NAtoms.mean()), 2),
               "Reversed": round(float(G.Reversed.mean()), 3)}
        for T in Config.Temperatures:
            Row[f"N{T}"] = int((G.Temp == T).sum())
        Rows.append(Row)
    Eq = pd.DataFrame(Rows).sort_values("N", ascending=False)
    Eq.to_csv(os.path.join(OutDir, "Equations.csv"), index=False)
    EqOf = dict(zip(Eq.Signature, Eq.Equation))
    TexOf = dict(zip(Eq.Signature, Eq.Latex))

    # 2. Event chains along atom paths (anions only).
    Anion = Trans[Trans.Species.isin(["C", "N"])].sort_values(["Traj", "AtomId", "OnsetPs"])
    ChainsByPath = defaultdict(list)
    for (Traj, AtomId), G in Anion.groupby(["Traj", "AtomId"], sort=False):
        Path = " > ".join([G.From.iloc[0]] + G.To.tolist())
        Chain = tuple(SigOf.get(K, "?") for K in G.EventKey)
        ChainsByPath[(G.Species.iloc[0], Path)].append(Chain)
    ChainRows = []
    for (Sp, Path), Chains in ChainsByPath.items():
        Top, NTop = Counter(Chains).most_common(1)[0]
        ChainRows.append({"Species": Sp, "Path": Path, "Atoms": len(Chains), "TopChain": " ; ".join(Top), "TopChainAtoms": NTop,
                          "TopChainEquations": " ; ".join(EqOf.get(S, Equation(S)[0]) for S in Top),
                          "DistinctChains": len(set(Chains))})
    Chains = pd.DataFrame(ChainRows).sort_values(["Species", "Atoms"], ascending=[True, False])
    Chains.to_csv(os.path.join(OutDir, "Chains.csv"), index=False)

    # 3. Network: transition classes with their dominant event signature and kinetics.
    ClassSig = defaultdict(Counter)
    for R in Anion.itertuples():
        ClassSig[(R.Species, R.From, R.To)][SigOf.get(R.EventKey, "?")] += 1
    Edges = []
    for (Sp, F, T), Sigs in ClassSig.items():
        Dom, NDom = Sigs.most_common(1)[0]
        R = Rates[(Rates.Species == Sp) & (Rates.From == F) & (Rates.To == T)]
        A = Arr[(Arr.Species == Sp) & (Arr.From == F) & (Arr.To == T)]
        Edges.append({"Species": Sp, "From": F, "To": T, "Events": int(sum(Sigs.values())),
                      "DominantSignature": Dom, "DominantShare": round(NDom / sum(Sigs.values()), 3),
                      "Equation": EqOf.get(Dom, Equation(Dom)[0]), "Latex": TexOf.get(Dom, Equation(Dom)[1]),
                      "Lambda": {int(Rr.Temp): float(Rr.Lambda) for Rr in R.itertuples()},
                      "Ea_eV": (None if len(A) == 0 or pd.isna(A.iloc[0].get("R2", np.nan)) else round(float(A.iloc[0].Ea_eV), 3)),
                      "R2": (None if len(A) == 0 or pd.isna(A.iloc[0].get("R2", np.nan)) else round(float(A.iloc[0].R2), 2))})
    EdgeOf = {(E["Species"], E["From"], E["To"]): E for E in Edges}
    with open(os.path.join(OutDir, "Network.json"), "w", encoding="utf-8") as Fh:
        json.dump({"Dataset": Args.dataset, "Tag": Args.tag, "Level": Args.level, "HorizonPs": Args.horizon_ps, "Edges": Edges}, Fh, indent=1)

    # 4. Routes: Markov routes annotated with the dominant event of each step.
    PathN = {(R.Species, R.Path): int(R.N) for R in Paths.itertuples()}
    RouteRows = []
    for Sp in ("C", "N"):
        M = Markov[(Markov.Species == Sp) & (Markov.Steps >= 1)].copy()
        if len(M) == 0:
            continue
        M["EndGroup"] = np.where(M.End == "Removed", "gas", np.where(M.End.str.startswith("Chain"), "chain", "other"))
        for Group in ("gas", "chain"):
            Sub = M[M.EndGroup == Group].sort_values("Probability", ascending=False).head(Args.routes_per_end)
            for R in Sub.itertuples():
                States = R.Path.split(" > ")
                Steps = []
                for F, T in zip(States[:-1], States[1:]):
                    E = EdgeOf.get((Sp, F, T))
                    Steps.append({"From": F, "To": T, "Equation": E["Equation"] if E else f"{F} → {T}",
                                  "Latex": E["Latex"] if E else "", "Events": E["Events"] if E else 0,
                                  "DominantSignature": E["DominantSignature"] if E else "", "DominantShare": E["DominantShare"] if E else None,
                                  "Ea_eV": E["Ea_eV"] if E else None, "R2": E["R2"] if E else None})
                RouteRows.append({"Species": Sp, "EndGroup": Group, "Route": R.Path, "Probability": round(float(R.Probability), 4),
                                  "AtomsFollowing": PathN.get((Sp, R.Path), 0), "Steps": len(Steps), "StepsJson": json.dumps(Steps, ensure_ascii=False),
                                  "ChainText": " ; ".join(S["Equation"] for S in Steps)})
    Routes = pd.DataFrame(RouteRows)
    Routes.to_csv(os.path.join(OutDir, "Routes.csv"), index=False)

    # 5. Mechanism note.
    Lines = [f"# Mechanism, {Args.dataset} ({Args.tag}, {Args.level}, {Args.horizon_ps:.0f} ps)", "",
             "Routes from the Markov chain of Stage 7 (branching ratios with at least 5 transitions per branch), each step "
             "annotated with the dominant event signature rendered as a balanced equation, the class's event count over 16 cells, "
             "and its four-temperature barrier where the fit has R2 >= 0.8. Generated by Pipeline/Stage8_Mechanism.py.", ""]
    for Sp in ("C", "N"):
        for Group, Label in (("gas", "to the gas"), ("chain", "into a chain")):
            Sub = Routes[(Routes.Species == Sp) & (Routes.EndGroup == Group)] if len(Routes) else Routes
            if len(Sub) == 0:
                continue
            Lines += [f"## {Sp}: routes {Label}", ""]
            for R in Sub.itertuples():
                Lines += [f"**{R.Route}** (Markov probability {R.Probability:.2f}; {R.AtomsFollowing} atoms followed exactly this path)", ""]
                for K, S in enumerate(json.loads(R.StepsJson), 1):
                    EaText = f", Ea {S['Ea_eV']:.2f} eV (R² {S['R2']:.2f})" if S["Ea_eV"] is not None and S["R2"] is not None and S["R2"] >= 0.8 else ""
                    Lines.append(f"{K}. {S['Equation']}  ({S['Events']} events; dominant event {S['DominantShare']:.0%}{EaText})")
                Lines.append("")
    Lines += ["## Most followed paths and their most common event chains", ""]
    for R in Chains[Chains.Atoms >= 5].head(12).itertuples():
        Lines.append(f"- {R.Species}: {R.Path} ({R.Atoms} atoms; {R.TopChainAtoms} share the chain): {R.TopChainEquations}")
    with open(os.path.join(OutDir, "Mechanism.md"), "w", encoding="utf-8") as Fh:
        Fh.write("\n".join(Lines) + "\n")

    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(f"{len(Eq)} signatures with >= {Args.min_events} events rendered; {len(Chains)} atom paths; {len(Edges)} classes; {len(Routes)} routes")
        print(Eq[["Signature", "Equation", "N"]].head(20).to_string(index=False))
        print()
        if len(Routes):
            print(Routes[["Species", "EndGroup", "Route", "Probability", "AtomsFollowing", "ChainText"]].to_string(index=False))
    print(f"DONE {StageName} in {time.perf_counter() - T0:.0f} s -> {OutDir}", flush=True)


if __name__ == "__main__":
    Main()
