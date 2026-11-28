"""Stage 5: per-atom state series -> confirmed transitions -> multi-atom events.

1. Map every Stage-4 micro-state to a macro-state (dominant rule label + rounded
   Zr/C/O coordination of the component, from Stage-3 Clusters.csv; optional
   hand-written overrides in Pipeline/MacroStates_<tag>.json).
2. Per atom, apply the Paper-1 persistence rule on the macro-state series: a new
   state is confirmed once it has persisted --persistence-ps (default 0.2). Atoms
   that leave the box get the terminal state "Removed".
3. A transition = (atom, onset time, confirmed time, from, to). Transitions in one
   trajectory are linked into an event when their onsets are within --time-window
   ps AND their onset positions are within --space-cutoff A (minimum image).
   Connected components of that graph are the events.
4. Event signature = sorted multiset of "Species:From>To" over the atoms of the
   event, restricted to --signature-species (default C,N,O; Zr changes are kept in
   the full signature column).

Usage (from Pipeline/):
    python Stage5_Events.py --tag ZrC --dataset ZrC
    python Stage5_Events.py --tag ZrC --dataset ZrC --trajectories 1273_1

Inputs : Cache/Stage4_Classify/<tag>/<dataset>/<traj>.npz, Cache/Stage3_Cluster/<tag>/Clusters.csv
Outputs: Cache/Stage5_Events/<tag>/<dataset>/
    MacroStates.json      micro -> macro map actually used
    Transitions.parquet   one row per confirmed transition
    Events.parquet        one row per event (linked transitions)
    Signatures.csv        one row per distinct signature: counts per temperature, mean size
    Timelines/<traj>.json per-atom confirmed macro-state timelines (for Stage 6 kinetics)
"""

import os
import sys
import json
import time
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config   # noqa: E402

StageName = "Stage5_Events"


# --------------------------------------------------------------- macro map ---
def FamilyName(Element, Label, MeanNZr, MeanNC, MeanNN, MeanNO):
    """Chemical family of a component (declared convention, see Notes/ClusterAtlas_ZrC.md).

    Zr counts are dropped where they only track thermal bond flicker (scale O, O on C,
    adsorbed O2, lattice and chain C). What is kept: the O count on an anion (carbonyl
    formation), anion neighbours on an anion (chain membership), and for Zr a coarse
    C-vs-O cage class.
    """
    O = int(round(MeanNO))
    NC, NN = int(round(MeanNC)), int(round(MeanNN))
    if Element in ("C", "N"):
        Base = {"Chain": "Chain", "Lattice": "Lattice", "Displaced": "Displaced"}.get(Label, Label)
        # Keep the cross-anion partner (C-N vs C-C vs N-N bonds), drop the same-element count.
        Partner = ""
        if Element == "C" and NN >= 1:
            Partner = f"_N{NN}"
        if Element == "N":
            Partner = (f"_C{NC}" if NC >= 1 else "") + (f"_N{NN}" if NN >= 1 else "")
        return Base + Partner + (f"_O{O}" if O else "")
    if Element == "O":
        if Label in ("O_onC", "O_onC_Zr"):
            return "O_onC"
        return Label
    if Element == "Zr":
        if Label == "Zr_carbide":
            return "Zr_carbide" if O == 0 else "Zr_carbide_O1"
        if MeanNC >= 3.5:
            return "Zr_interface"
        return "Zr_oxide_C" if MeanNC >= 0.5 else "Zr_oxide"
    return Label


def BuildMacroMap(Tag, Level="family"):
    """{(Element, Component): StateName} from Clusters.csv, with optional overrides.

    Level "macro": AutoName without the component index (dominant label + rounded
    Zr/C/O counts). Level "family": FamilyName() above.
    """
    Clusters = pd.read_csv(os.path.join(Config.CacheDir, "Stage3_Cluster", Tag, "Clusters.csv"))
    Macro = {}
    for R in Clusters.itertuples():
        if Level == "component":
            Name = f"{R.Element}{int(R.Cluster):02d}"          # raw mixture component, no labels
        elif Level == "macro":
            Name = R.AutoName.split("_", 1)[1] if "_" in R.AutoName else R.AutoName
        else:
            Name = FamilyName(R.Element, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO)
        Macro[(R.Element, int(R.Cluster))] = Name
    OverridePath = os.path.join(Config.PipelineDir, f"MacroStates_{Tag}_{Level}.json")
    if os.path.exists(OverridePath):
        for Key, Name in json.load(open(OverridePath)).items():
            El, Comp = Key.split(":")
            Macro[(El, int(Comp))] = Name
    return Macro


SplitChannels = ("Label", "Partner", "Ocount")     # the three things an anion family name reads


def ChannelFrame(Element, Label, NC, NN, NO):
    """The naming channels of anion environments as integer/str arrays (partner and O counts capped at 2)."""
    Partner = NN if Element == "C" else NC
    return {"Label": np.asarray(Label).astype(str),
            "Partner": np.minimum(np.asarray(Partner), 2).astype(int),
            "Ocount": np.minimum(np.asarray(NO), 2).astype(int)}


def MixedSplits(Tag, Threshold=0.7, Channels=("Partner", "Ocount")):
    """Anion components that are mixed along a naming channel, and how to split them.

    The family name of a component reads three things: the dominant rule label, the
    cross-anion partner count and the O count. A component whose environments do not
    agree on one of the Channels asked for (modal share below Threshold on the learning
    set of the fitted datasets) is split along every such channel at classification
    time, using each sample's own value; every sub-population is named from its own
    means. Default channels are the two bond counts; the rule label is a Zr-count rule
    and splitting on it would redefine the engulfed states, so it is opt-in. This is
    what turns the ZrC0.75N0.25 component that held both C-N pairs and N-free surface
    carbons into two states. Components mixed only in a channel not asked for are
    returned under key "Info" for the log. Returns ({(Element, Component): {"Channels",
    "Names", "Shares"}}, [info strings])."""
    Dir = os.path.join(Config.CacheDir, "Stage3_Cluster", Tag)
    ProvPath = os.path.join(Dir, "Provenance.json")
    Prov = json.load(open(ProvPath)) if os.path.exists(ProvPath) else {"PcaTag": Tag, "FitDatasets": None}
    Index = pd.read_parquet(os.path.join(Config.CacheDir, "Stage2_Pca", Prov["PcaTag"], "Index.parquet"),
                            columns=["Dataset", "Species", "RuleLabel", "NC", "NN", "NO", "NZr"])
    Index["Cluster"] = np.load(os.path.join(Dir, "Labels.npz"))["Cluster"]
    if Prov.get("FitDatasets"):
        Index = Index[Index.Dataset.isin(Prov["FitDatasets"])]
    Splits, Info = {}, []
    for Element in ("C", "N"):
        Sub = Index[(Index.Species == Element) & (Index.Cluster >= 0)]
        if len(Sub) == 0:
            continue
        Ch = ChannelFrame(Element, Sub.RuleLabel.to_numpy(), Sub.NC.to_numpy(), Sub.NN.to_numpy(), Sub.NO.to_numpy())
        Sub = Sub.assign(**Ch)
        for Comp, G in Sub.groupby("Cluster"):
            MixedAll = {C: G[C].value_counts(normalize=True) for C in SplitChannels
                        if G[C].value_counts(normalize=True).iloc[0] < Threshold}
            Mixed = [C for C in SplitChannels if C in MixedAll and C in Channels]
            for C in MixedAll:
                if C not in Channels:
                    Info.append(f"{Element}{int(Comp):02d} mixed in {C} (not split): "
                                + ", ".join(f"{K} {V:.0%}" for K, V in MixedAll[C].items()))
            if not Mixed:
                continue
            Names, Shares = {}, {}
            for Key, H in G.groupby(Mixed):
                Key = Key if isinstance(Key, tuple) else (Key,)
                KeyStr = "|".join(str(K) for K in Key)
                Names[KeyStr] = FamilyName(Element, H.RuleLabel.mode().iloc[0], H.NZr.mean(), H.NC.mean(), H.NN.mean(), H.NO.mean())
                Shares[KeyStr] = round(len(H) / len(G), 3)
            Splits[(Element, int(Comp))] = {"Channels": Mixed, "Names": Names, "Shares": Shares}
    return Splits, Info


def ResolveMacro(Species, State, Rule, NC, NN, NO, Macro, Splits):
    """Per-row macro state: the component's name, or for a split component the sub-state
    read from the row's own channel values. All inputs are arrays of one length."""
    Species, State = np.asarray(Species), np.asarray(State)
    Names = np.array([Macro.get((S, int(C)), f"{S}_unmodelled") for S, C in zip(Species, State)], dtype=object)
    for (El, Comp), Sp in Splits.items():
        Mask = (Species == El) & (State == Comp)
        if not Mask.any():
            continue
        Ch = ChannelFrame(El, np.asarray(Rule)[Mask], np.asarray(NC)[Mask], np.asarray(NN)[Mask], np.asarray(NO)[Mask])
        Cols = [Ch[C] for C in Sp["Channels"]]
        Base = Macro.get((El, Comp), f"{El}_unmodelled")
        Names[Mask] = [Sp["Names"].get("|".join(str(V[I]) for V in Cols), Base) for I in range(int(Mask.sum()))]
    return Names


def SplitsToJson(Splits):
    return {f"{El}:{Comp}": Sp for (El, Comp), Sp in Splits.items()}


def SplitsFromJson(Obj):
    return {(K.split(":")[0], int(K.split(":")[1])): V for K, V in Obj.items()}


def KineticLump(Trans, Macro, CompMap, Tag, Threshold, MinCount):
    """Label-free lumping: merge states whose mutual transitions are fast-reversing.

    Trans holds transitions at the CURRENT state level (names in Macro). For every
    unordered pair (a, b) of states of one element with at least MinCount transitions
    in the two directions together, the symmetric reversal score is the count-weighted
    mean of the reversal fractions a->b and b->a; pairs with score >= Threshold are
    joined (union-find). Names are given afterwards for readability only: the family
    name of the lump's largest mixture component plus an index, e.g. "Lattice~1", so
    downstream tools can still recognise chain or removed states.
    Returns (new Macro map component -> state, lump table, pair table)."""
    Clusters = pd.read_csv(os.path.join(Config.CacheDir, "Stage3_Cluster", Tag, "Clusters.csv"))
    Size = {f"{R.Element}{int(R.Cluster):02d}": int(R.N) for R in Clusters.itertuples()}
    Family = {f"{R.Element}{int(R.Cluster):02d}":
              FamilyName(R.Element, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO)
              for R in Clusters.itertuples()}
    Pair = (Trans[(Trans.To != "Removed")].groupby(["Species", "From", "To"])
            .agg(N=("Reversed", "size"), Rev=("Reversed", "mean")).reset_index())
    Stat = {(R.From, R.To): (R.N, R.Rev) for R in Pair.itertuples()}
    States = sorted(set(Macro.values()))
    Parent = {Name: Name for Name in States}

    def Find(A):
        while Parent[A] != A:
            Parent[A] = Parent[Parent[A]]
            A = Parent[A]
        return A

    PairRows = []
    for (A, B) in {tuple(sorted(K)) for K in Stat}:
        NAB, RAB = Stat.get((A, B), (0, 0.0))
        NBA, RBA = Stat.get((B, A), (0, 0.0))
        N = NAB + NBA
        Score = (NAB * RAB + NBA * RBA) / N if N else 0.0
        Merge = N >= MinCount and Score >= Threshold
        PairRows.append({"A": A, "B": B, "N_AB": NAB, "N_BA": NBA, "Score": Score, "Merged": Merge})
        if Merge:
            Ra, Rb = Find(A), Find(B)
            if Ra != Rb:
                Parent[Rb] = Ra
    # Members of every new lump, expressed in mixture components.
    Members = {}
    for Key, Comp in CompMap.items():
        Members.setdefault(Find(Macro[Key]), []).append(Comp)
    Counter = {}
    NewName = {}
    LumpRows = []
    for Root, Comps in sorted(Members.items(), key=lambda KV: -sum(Size.get(M, 0) for M in KV[1])):
        Largest = max(Comps, key=lambda M: Size.get(M, 0))
        Base = Family[Largest]
        Counter[Base] = Counter.get(Base, 0) + 1
        NewName[Root] = f"{Base}~{Counter[Base]}"
        LumpRows.append({"Lump": NewName[Root], "Members": " ".join(sorted(Comps)),
                         "N": sum(Size.get(M, 0) for M in Comps),
                         "Families": " ".join(sorted({Family[M] for M in Comps}))})
    NewMacro = {Key: NewName[Find(Macro[Key])] for Key in CompMap}
    return NewMacro, pd.DataFrame(LumpRows), pd.DataFrame(PairRows).sort_values("Score", ascending=False)


# ------------------------------------------------------------- persistence ---
def ConfirmedTimeline(Times, States, PersistencePs):
    """Paper-1 persistence on a raw state series. Returns [(State, OnsetPs, ConfirmedPs), ...].

    The first state is taken as confirmed at its first time. A different raw state
    opens a pending window; it is confirmed once it has persisted PersistencePs
    without interruption; a return to the current state cancels the pending window.
    """
    Timeline = [(States[0], Times[0], Times[0])]
    Current = States[0]
    Pending = None
    for T, S in zip(Times[1:], States[1:]):
        if S == Current:
            Pending = None
            continue
        if Pending is not None and Pending[0] == S:
            if T - Pending[1] >= PersistencePs:
                Current = S
                Timeline.append((S, Pending[1], T))
                Pending = None
        else:
            Pending = (S, T)
    return Timeline


# ------------------------------------------------------------------- events ---
def LinkEvents(Trans, Dataset, TimeWindowPs, SpaceCutoffA):
    """Union-find over transitions of one trajectory. Returns event id per transition."""
    n = len(Trans)
    Parent = np.arange(n)

    def Find(I):
        while Parent[I] != I:
            Parent[I] = Parent[Parent[I]]
            I = Parent[I]
        return I

    Order = np.argsort(Trans.OnsetPs.to_numpy())
    Onset = Trans.OnsetPs.to_numpy()[Order]
    Pos = Trans[["X", "Y", "Z"]].to_numpy()[Order]
    for A in range(n):
        B = A + 1
        while B < n and Onset[B] - Onset[A] <= TimeWindowPs:
            Delta = Config.MinimumImage(Pos[B] - Pos[A], Dataset)
            if np.linalg.norm(Delta) <= SpaceCutoffA:
                Ra, Rb = Find(Order[A]), Find(Order[B])
                if Ra != Rb:
                    Parent[Rb] = Ra
            B += 1
    Roots = np.array([Find(I) for I in range(n)])
    _, EventIds = np.unique(Roots, return_inverse=True)
    return EventIds


def Signature(Group, SpeciesSet):
    Items = [f"{R.Species}:{R.From}>{R.To}" for R in Group.itertuples()
             if SpeciesSet is None or R.Species in SpeciesSet]
    return " + ".join(sorted(Items)) if Items else "(Zr only)"


# ------------------------------------------------------------------- driver ---
def ProcessTrajectory(Tag, Dataset, Temp, Sim, Macro, Args, OutDir, WriteTimelines=True, Splits=None):
    Traj = Config.TrajectoryName(Temp, Sim)
    Path = os.path.join(Config.CacheDir, "Stage4_Classify", Tag, Dataset, f"{Traj}.npz")
    if not os.path.exists(Path):
        return None, None, f"{Dataset}/{Traj}: no Stage-4 file, skipped"
    Z = np.load(Path)
    Meta = json.loads(str(Z["Meta"]))
    Species = np.array(Config.Species)[Z["SpeciesCode"]]
    D = pd.DataFrame({"TimeFs": Z["TimeFs"], "AtomId": Z["AtomId"], "Species": Species,
                      "State": Z["State"], "X": Z["Position"][:, 0], "Y": Z["Position"][:, 1],
                      "Z": Z["Position"][:, 2],
                      "NC": Z["Counts"][:, 0], "NN": Z["Counts"][:, 1],
                      "NO": Z["Counts"][:, 2], "NZr": Z["Counts"][:, 3],
                      "Rule": Z["RuleLabel"]})
    D["Macro"] = ResolveMacro(D.Species, D.State, D.Rule, D.NC, D.NN, D.NO, Macro, Splits or {})
    D = D.sort_values(["AtomId", "TimeFs"])
    LastTimePs = Meta["LastTimeFs"] / 1000.0

    Transitions = []
    Timelines = {}
    for AtomId, G in D.groupby("AtomId", sort=False):
        Times = G.TimeFs.to_numpy() / 1000.0
        States = G.Macro.to_numpy()
        Tl = ConfirmedTimeline(Times, States, Args.persistence_ps)
        Sp = G.Species.iloc[0]
        # Removal from the box: terminal state, no persistence needed.
        if Times[-1] < LastTimePs - 1.5 * Args.time_stride_fs / 1000.0:
            Tl.append(("Removed", Times[-1], Times[-1]))
        Timelines[int(AtomId)] = {"Species": Sp, "FirstPs": float(Times[0]),
                                  "Timeline": [[S, round(float(A), 4), round(float(B), 4)] for S, A, B in Tl]}
        Xs, Ys, Zs = G.X.to_numpy(), G.Y.to_numpy(), G.Z.to_numpy()
        Counts = G[["NC", "NN", "NO", "NZr"]].to_numpy(dtype=float)
        HalfWindow = max(1, int(round(Args.bond_window_ps / (Args.time_stride_fs / 1000.0))))
        for J in range(1, len(Tl)):
            S, Onset, Confirmed = Tl[J]
            Prev = Tl[J - 1][0]
            # Reversal: the atom's next confirmed change goes straight back within 1 ps.
            Reversed = (J + 1 < len(Tl) and Tl[J + 1][0] == Prev
                        and Tl[J + 1][1] - Onset <= Args.reversal_ps)
            K = int(np.searchsorted(Times, Onset))
            K = min(K, len(Times) - 1)
            # Bond-count change across the transition: mean counts in the window before the
            # onset against the window after confirmation. A state change without any bond
            # change is classifier flicker, whatever its name says.
            Before = Counts[max(0, K - HalfWindow):K] if K > 0 else Counts[:1]
            if S == "Removed":
                Delta = -Before.mean(axis=0)            # the atom left the box: every bond broke
            else:
                KC = min(int(np.searchsorted(Times, Confirmed)), len(Times) - 1)
                After = Counts[KC:KC + HalfWindow] if KC < len(Times) else Counts[-1:]
                Delta = After.mean(axis=0) - Before.mean(axis=0) if len(Before) and len(After) else np.zeros(4)
            Transitions.append({"Dataset": Dataset, "Traj": Traj, "Temp": Temp, "Sim": Sim,
                                "AtomId": int(AtomId), "Species": Sp, "From": Prev, "To": S,
                                "OnsetPs": float(Onset), "ConfirmedPs": float(Confirmed),
                                "Reversed": bool(Reversed),
                                "dNC": float(Delta[0]), "dNN": float(Delta[1]),
                                "dNO": float(Delta[2]), "dNZr": float(Delta[3]),
                                "BondChanged": bool(S == "Removed" or np.any(np.abs(Delta) >= 0.5)),
                                "X": float(Xs[K]), "Y": float(Ys[K]), "Z": float(Zs[K])})
        if Args.drop_flicker:
            # Keep only transitions that changed a bond; the atom stays in its last kept
            # state across a dropped one, and a later return to that state is dropped too.
            Kept = [Tl[0]]
            Mine = [Tr for Tr in Transitions if Tr["AtomId"] == int(AtomId)]
            Accepted = []
            for Tr in Mine:
                if not Tr["BondChanged"] or Tr["To"] == Kept[-1][0]:
                    continue
                Tr["From"] = Kept[-1][0]
                Kept.append((Tr["To"], Tr["OnsetPs"], Tr["ConfirmedPs"]))
                Accepted.append(Tr)
            Transitions = [Tr for Tr in Transitions if Tr["AtomId"] != int(AtomId)] + Accepted
            Timelines[int(AtomId)]["Timeline"] = [[S_, round(float(A_), 4), round(float(B_), 4)] for S_, A_, B_ in Kept]
    Trans = pd.DataFrame(Transitions)
    if len(Trans):
        Trans["Event"] = LinkEvents(Trans, Dataset, Args.time_window_ps, Args.space_cutoff)
    if WriteTimelines:
        TlDir = os.path.join(OutDir, "Timelines")
        os.makedirs(TlDir, exist_ok=True)
        with open(os.path.join(TlDir, f"{Traj}.json"), "w") as Fh:
            json.dump({"Dataset": Dataset, "Trajectory": Traj, "Temperature_K": Temp,
                       "LastTimePs": LastTimePs, "PersistencePs": Args.persistence_ps,
                       "Atoms": Timelines}, Fh)
    NEvents = int(Trans.Event.nunique()) if len(Trans) else 0
    return Trans, Timelines, (f"{Dataset}/{Traj}: {len(D.AtomId.unique())} atoms, "
                              f"{len(Trans)} transitions, {NEvents} events")


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC", choices=Config.Datasets)
    Parser.add_argument("--trajectories", default="")
    Parser.add_argument("--level", default="family", choices=["family", "macro", "component", "kinetic"])
    Parser.add_argument("--out-suffix", default="",
                        help="write to <level>__<suffix> instead of <level> (sensitivity variants)")
    Parser.add_argument("--lump-threshold", type=float, default=0.3,
                        help="kinetic level: merge component pairs whose symmetric 1 ps reversal score is >= this")
    Parser.add_argument("--lump-min-count", type=int, default=20,
                        help="kinetic level: minimum transitions (both directions) before a pair is judged")
    Parser.add_argument("--lump-max-iter", type=int, default=6)
    Parser.add_argument("--persistence-ps", type=float, default=0.2)
    Parser.add_argument("--reversal-ps", type=float, default=1.0,
                        help="a transition counts as reversed if the atom returns within this time")
    Parser.add_argument("--bond-window-ps", type=float, default=0.2,
                        help="window before the onset and after confirmation over which bond counts are averaged")
    Parser.add_argument("--drop-flicker", action="store_true",
                        help="keep only transitions that change a bond count by >= 0.5 (removals always count)")
    Parser.add_argument("--no-split", action="store_true",
                        help="family level: do not split components that are mixed along a naming channel")
    Parser.add_argument("--split-threshold", type=float, default=0.7,
                        help="family level: a component is mixed in a channel when its modal share is below this")
    Parser.add_argument("--split-channels", default="Partner,Ocount",
                        help="naming channels a mixed component is split on (Partner, Ocount, Label)")
    Parser.add_argument("--time-stride-fs", type=float, default=50.0,
                        help="stride used in Stage 4 (for the removal test)")
    Parser.add_argument("--time-window-ps", type=float, default=0.3)
    Parser.add_argument("--space-cutoff", type=float, default=3.5)
    Parser.add_argument("--signature-species", default="C,N,O")
    Args = Parser.parse_args()

    T0 = time.perf_counter()
    OutName = f"{Args.level}__{Args.out_suffix}" if Args.out_suffix else Args.level
    OutDir = Config.StageCacheDir(StageName, os.path.join(Args.tag, Args.dataset, OutName))
    SpeciesSet = set(S for S in Args.signature_species.split(",") if S)
    Wanted = Config.ParseTrajectoryFilter(Args.trajectories)
    if Args.level == "kinetic":
        # Iterate: measure fast-reversing exchanges at the current state level, merge,
        # repeat until no pair crosses the threshold (transitive closure across passes).
        CompMap = BuildMacroMap(Args.tag, "component")
        Macro = dict(CompMap)
        for Iteration in range(1, Args.lump_max_iter + 1):
            Pass = []
            for D, T, S in Config.AllTrajectories(Args.dataset):
                if Wanted is not None and (T, S) not in Wanted:
                    continue
                Tr, _, _ = ProcessTrajectory(Args.tag, D, T, S, Macro, Args, OutDir, WriteTimelines=False)
                if Tr is not None and len(Tr):
                    Pass.append(Tr)
            NewMacro, LumpTable, PairTable = KineticLump(pd.concat(Pass, ignore_index=True), Macro, CompMap,
                                                         Args.tag, Args.lump_threshold, Args.lump_min_count)
            NStates = len(set(NewMacro.values()))
            print(f"  kinetic lumping pass {Iteration}: {len(set(Macro.values()))} -> {NStates} states "
                  f"({int(PairTable.Merged.sum())} pairs merged)", flush=True)
            Macro = NewMacro
            if PairTable.Merged.sum() == 0:
                break
        LumpTable.to_csv(os.path.join(OutDir, "Lumps.csv"), index=False)
        PairTable.to_csv(os.path.join(OutDir, "LumpPairs.csv"), index=False, float_format="%.3f")
        print(f"  kinetic lumping: {len(CompMap)} components -> {len(LumpTable)} states "
              f"(threshold {Args.lump_threshold}, min count {Args.lump_min_count})")
        with pd.option_context("display.width", 200, "display.max_colwidth", 80):
            print(LumpTable.to_string(index=False))
    else:
        Macro = BuildMacroMap(Args.tag, Args.level)
    Splits = {}
    if Args.level == "family" and not Args.no_split:
        Splits, Info = MixedSplits(Args.tag, Args.split_threshold, tuple(C for C in Args.split_channels.split(",") if C))
        for Line in Info:
            print("  " + Line, flush=True)
        Rows = []
        for (El, Comp), Sp in sorted(Splits.items()):
            print(f"  split {El}{Comp:02d} ({Macro[(El, Comp)]}) by {'+'.join(Sp['Channels'])}: "
                  + ", ".join(f"{K} -> {N} ({Sp['Shares'][K]:.0%})" for K, N in Sp["Names"].items()), flush=True)
            Rows += [{"Element": El, "Component": Comp, "BaseName": Macro[(El, Comp)], "Channels": "+".join(Sp["Channels"]),
                      "Key": K, "Name": N, "Share": Sp["Shares"][K]} for K, N in Sp["Names"].items()]
        pd.DataFrame(Rows, columns=["Element", "Component", "BaseName", "Channels", "Key", "Name", "Share"]).to_csv(
            os.path.join(OutDir, "Splits.csv"), index=False)
        print(f"  {len(Splits)} mixed anion components split (threshold {Args.split_threshold})", flush=True)
    MacroJson = {f"{E}:{C}": N for (E, C), N in Macro.items()}
    if Splits:
        MacroJson["__splits__"] = SplitsToJson(Splits)
    with open(os.path.join(OutDir, "MacroStates.json"), "w") as Fh:
        json.dump(MacroJson, Fh, indent=1)

    AllTrans = []
    for D, T, S in Config.AllTrajectories(Args.dataset):
        if Wanted is not None and (T, S) not in Wanted:
            continue
        Trans, _, Message = ProcessTrajectory(Args.tag, D, T, S, Macro, Args, OutDir, Splits=Splits)
        print("  " + Message, flush=True)
        if Trans is not None and len(Trans):
            AllTrans.append(Trans)
    if not AllTrans:
        print("no transitions")
        return
    Trans = pd.concat(AllTrans, ignore_index=True)
    Trans["EventKey"] = Trans.Traj + ":" + Trans.Event.astype(str)
    Trans.to_parquet(os.path.join(OutDir, "Transitions.parquet"), index=False)

    Events = []
    for Key, G in Trans.groupby("EventKey", sort=False):
        Events.append({"EventKey": Key, "Dataset": G.Dataset.iloc[0], "Traj": G.Traj.iloc[0],
                       "Temp": int(G.Temp.iloc[0]), "OnsetPs": float(G.OnsetPs.min()),
                       "SpanPs": float(G.OnsetPs.max() - G.OnsetPs.min()),
                       "NAtoms": len(G), "NAnion": int(G.Species.isin(SpeciesSet).sum()),
                       "Reversed": float(G.Reversed.mean()),
                       "BondChanged": float(G.BondChanged.mean()),
                       "Signature": Signature(G, SpeciesSet), "FullSignature": Signature(G, None),
                       "X": float(G.X.mean())})
    Events = pd.DataFrame(Events)
    Events.to_parquet(os.path.join(OutDir, "Events.parquet"), index=False)

    Sig = Events.groupby("Signature").agg(Count=("EventKey", "size"), MeanAtoms=("NAtoms", "mean"),
                                          Reversed=("Reversed", "mean"), BondChanged=("BondChanged", "mean"),
                                          FirstPs=("OnsetPs", "min"), LastPs=("OnsetPs", "max"),
                                          NTraj=("Traj", "nunique"))
    for T in Config.Temperatures:
        Sig[f"N{T}"] = Events[Events.Temp == T].groupby("Signature").size()
    Sig = Sig.fillna(0).sort_values("Count", ascending=False)
    Sig.to_csv(os.path.join(OutDir, "Signatures.csv"), float_format="%.2f")

    print(f"\n{len(Trans)} transitions, {len(Events)} events, {len(Sig)} distinct signatures "
          f"({(Sig.Count >= 5).sum()} with >= 5 events)")
    Show = Sig.head(40).reset_index()
    Show["Signature"] = Show.Signature.str.slice(0, 110)
    with pd.option_context("display.width", 250, "display.max_colwidth", 115, "display.max_rows", 60):
        print(Show.to_string(index=False, float_format=lambda V: f"{V:.2f}"))
    print(f"DONE {StageName} in {time.perf_counter() - T0:.0f} s -> {OutDir}", flush=True)


if __name__ == "__main__":
    Main()
