"""Look at one event or one signature in the raw state series.

Usage (from Pipeline/):
    python ViewEvent.py --tag ZrC --dataset ZrC --event 1273_1:17
    python ViewEvent.py --tag ZrC --dataset ZrC --signature "C:Lattice_Zr5C0O1>Chain_Zr4C1O1" --n 3
    python ViewEvent.py ... --window-ps 1.0

Prints the transitions of the event, then for every participating atom its raw
macro-state, posterior, log-density and bonded neighbour counts on the Stage-4
samples within --window-ps of the event onset. Atoms that were bonded neighbours of
a participant at the onset (within the Paper-1 cutoffs) are listed with their states
too, so a "C:Lattice>Chain" event can be checked against what its cage did.
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Config    # noqa: E402
import Stage5_Events    # noqa: E402  (ResolveMacro, SplitsFromJson)


def LoadStage4(Tag, Dataset, Traj):
    Z = np.load(os.path.join(Config.CacheDir, "Stage4_Classify", Tag, Dataset, f"{Traj}.npz"))
    Species = np.array(Config.Species)[Z["SpeciesCode"]]
    D = pd.DataFrame({"TimePs": Z["TimeFs"] / 1000.0, "AtomId": Z["AtomId"], "Species": Species,
                      "State": Z["State"], "Posterior": Z["Posterior"], "LogLik": Z["LogLik"],
                      "NC": Z["Counts"][:, 0], "NN": Z["Counts"][:, 1], "NO": Z["Counts"][:, 2],
                      "NZr": Z["Counts"][:, 3], "Rule": Z["RuleLabel"],
                      "X": Z["Position"][:, 0], "Y": Z["Position"][:, 1], "Z": Z["Position"][:, 2]})
    return D


def Neighbours(Frame, AtomIds, Dataset):
    """Atom ids bonded to any of AtomIds in this frame (Paper-1 cutoffs, minimum image)."""
    P = Frame[["X", "Y", "Z"]].to_numpy()
    Sym = Frame.Species.to_numpy()
    Ids = Frame.AtomId.to_numpy()
    Out = set()
    for A in AtomIds:
        K = np.flatnonzero(Ids == A)
        if len(K) == 0:
            continue
        Delta = Config.MinimumImage(P - P[K[0]], Dataset)
        Dist = np.linalg.norm(Delta, axis=1)
        Cut = np.array([Config.PairCutoff(Sym[K[0]], S) for S in Sym])
        Out.update(Ids[(Dist < Cut) & (Ids != A)].tolist())
    return sorted(Out - set(AtomIds))


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--event", default=None, help="EventKey like 1273_1:17")
    Parser.add_argument("--signature", default=None, help="show the first --n events with this signature")
    Parser.add_argument("--n", type=int, default=2)
    Parser.add_argument("--window-ps", type=float, default=0.6)
    Parser.add_argument("--full", action="store_true", help="match --signature against the full signature (includes Zr)")
    Parser.add_argument("--skip", type=int, default=0, help="skip the first k matching events")
    Args = Parser.parse_args()

    EvDir = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Args.dataset, Args.level)
    Trans = pd.read_parquet(os.path.join(EvDir, "Transitions.parquet"))
    Events = pd.read_parquet(os.path.join(EvDir, "Events.parquet"))
    MacroJson = json.load(open(os.path.join(EvDir, "MacroStates.json")))
    Splits = Stage5_Events.SplitsFromJson(MacroJson.pop("__splits__", {}))
    MacroMap = {(K.split(":")[0], int(K.split(":")[1])): V for K, V in MacroJson.items()}

    def StateName(R, Sp):
        return Stage5_Events.ResolveMacro([Sp], [R.State], [R.Rule], [R.NC], [R.NN], [R.NO], MacroMap, Splits)[0]

    if Args.event:
        Keys = [Args.event]
    elif Args.signature:
        Column = Events.FullSignature if Args.full else Events.Signature
        Hits = Events[Column == Args.signature]
        if len(Hits) == 0:
            Hits = Events[Column.str.contains(Args.signature, regex=False)]
        Keys = Hits.EventKey.iloc[Args.skip:Args.skip + Args.n].tolist()
    else:
        Parser.error("give --event or --signature")

    for Key in Keys:
        Ev = Events[Events.EventKey == Key].iloc[0]
        Tr = Trans[Trans.EventKey == Key].sort_values("OnsetPs")
        Traj = Ev.Traj
        print("=" * 100)
        print(f"{Key}  T = {Ev.Temp} K  onset {Ev.OnsetPs:.2f} ps  span {Ev.SpanPs:.2f} ps  "
              f"{Ev.NAtoms} atoms\n  signature: {Ev.Signature}\n  full:      {Ev.FullSignature}")
        print(Tr[["AtomId", "Species", "From", "To", "OnsetPs", "ConfirmedPs", "X"]].to_string(index=False))
        D = LoadStage4(Args.tag, Args.dataset, Traj)
        T0 = Ev.OnsetPs
        Win = D[(D.TimePs >= T0 - Args.window_ps) & (D.TimePs <= T0 + Args.window_ps)]
        OnsetFrame = Win.iloc[(Win.TimePs - T0).abs().argsort()[:1]].TimePs.iloc[0]
        Frame = D[D.TimePs == OnsetFrame]
        Participants = Tr.AtomId.tolist()
        Nbrs = Neighbours(Frame, Participants, Args.dataset)
        for Group, Ids in (("participants", Participants), ("bonded neighbours at onset", Nbrs)):
            print(f"\n-- {Group}: {Ids}")
            for A in Ids:
                S = Win[Win.AtomId == A]
                if len(S) == 0:
                    continue
                Sp = S.Species.iloc[0]
                print(f"  atom {A} ({Sp}):")
                for R in S.itertuples():
                    print(f"      {R.TimePs:7.2f} ps  {StateName(R, Sp):<24} "
                          f"post {R.Posterior:.2f}  logdens {R.LogLik:6.1f}  "
                          f"Zr{R.NZr} C{R.NC} N{R.NN} O{R.NO}  {R.Rule}")


if __name__ == "__main__":
    Main()
