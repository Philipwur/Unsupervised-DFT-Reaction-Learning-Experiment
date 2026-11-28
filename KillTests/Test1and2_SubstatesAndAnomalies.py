"""Kill tests 1 and 2 for the learned states (fixed in advance on 2026-09-02).

T1  Reactive sub-states: within the Lattice_O1 family, do GMM microstates differ in
    fate? Per component: exposure, escalation/shed/departure events (attributed to
    the component occupied in the last 0.3 ps before the transition), Poisson LRT
    for escalation-rate homogeneity.
T2  Anomaly pass: (a) the lowest-0.1 %-log-density environments per species -- their
    count signatures vs bulk (enrichment); (b) a direct exotic-signature scan of ALL
    frames: O-O bonded oxygen outside O2 states (peroxo candidates), C with >=3 O,
    N with any O, C with >=3 C partners.
Horizon 140 ps. Output: printed report + Cache/Sensitivity/KillTests/{T1,T2}.csv.

Usage (from KillTests/, after Stages 1-5 with --drop-flicker --out-suffix nofl):
    python Test1and2_SubstatesAndAnomalies.py [dictionary tag, default ZrC]"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

Here = os.path.dirname(os.path.abspath(__file__))
Root = os.path.abspath(os.path.join(Here, ".."))
OutDir = os.path.join(Root, "Cache", "Sensitivity", "KillTests")
Tag = sys.argv[1] if len(sys.argv) > 1 else "ZrC"
Datasets = ("ZrC",)
os.makedirs(OutDir, exist_ok=True)
H = 140.0

# ---------------------------- Test 1 -------------------------------------------
print("==== T1: fate heterogeneity of Lattice_O1 microstates ====")
T1Rows = []
for Ds in Datasets:
    Base = os.path.join(Root, f"Cache/Stage5_Events/{Tag}/{Ds}/family__nofl")
    MS = json.load(open(os.path.join(Base, "MacroStates.json")))
    LatO1 = {int(K.split(":")[1]) for K, V in MS.items()
             if K.startswith("C:") and V == "Lattice_O1"}
    Exp = defaultdict(float)
    Ev = defaultdict(lambda: defaultdict(int))
    for F in sorted(glob.glob(os.path.join(
            Root, f"Cache/Stage4_Classify/{Tag}/{Ds}/*.npz"))):
        Traj = os.path.basename(F)[:-4]
        Z = np.load(F)
        CM = (Z["SpeciesCode"] == 0) & (Z["TimeFs"] <= H * 1000)
        Aid, TPs, St = Z["AtomId"][CM], Z["TimeFs"][CM] / 1000.0, Z["State"][CM]
        Order = np.lexsort((TPs, Aid))
        Aid, TPs, St = Aid[Order], TPs[Order], St[Order]
        Tl = json.load(open(os.path.join(Base, "Timelines", f"{Traj}.json")))
        for AKey, A in Tl["Atoms"].items():
            if A["Species"] != "C":
                continue
            Seq = [S for S in A["Timeline"] if float(S[1]) < H]
            End = min(float(Tl["LastTimePs"]), H)
            Onsets = [float(S[1]) for S in Seq]
            Stops = Onsets[1:] + [End]
            AM = Aid == int(AKey)
            ATp, ASt = TPs[AM], St[AM]
            for K, (S, T0, T1) in enumerate(zip(Seq, Onsets, Stops)):
                if S[0] != "Lattice_O1":
                    continue
                In = (ATp >= T0) & (ATp < T1)
                for Comp in ASt[In]:
                    Exp[int(Comp)] += 0.05
                # fate and its attributed component (last 0.3 ps of the interval)
                Fate = None
                if K + 1 < len(Seq):
                    Nxt = Seq[K + 1][0]
                    Fate = ("escalate" if Nxt == "Lattice_O2" else
                            "shed" if Nxt == "Lattice" else
                            "depart" if Nxt.startswith("Removed") else "other")
                if Fate:
                    Pre = (ATp >= T1 - 0.3) & (ATp < T1)
                    if Pre.any():
                        Ev[int(ASt[Pre][-1])][Fate] += 1
    Comps = sorted(Exp, key=lambda C: -Exp[C])
    # pool tiny components (<0.3 ns) into "rest"
    Major = [C for C in Comps if Exp[C] >= 300 * 0.001 * 1000]
    Major = [C for C in Comps if Exp[C] >= 0.3]
    Rest = [C for C in Comps if C not in Major]
    Groups = [(str(C), [C]) for C in Major] + ([("rest", Rest)] if Rest else [])
    NEsc, EExp = [], []
    for Name, Members in Groups:
        E = sum(Exp[C] for C in Members)
        Esc = sum(Ev[C]["escalate"] for C in Members)
        Shed = sum(Ev[C]["shed"] for C in Members)
        Dep = sum(Ev[C]["depart"] for C in Members)
        NEsc.append(Esc)
        EExp.append(E)
        print(f"  {Ds:10s} comp {Name:>4s}: exposure {E:6.2f} ns | escalate {Esc:3d} "
              f"({1000 * Esc / E / 1000:.2f}/ns) | shed {Shed} | depart {Dep}")
        T1Rows.append({"Dataset": Ds, "Component": Name, "ExposureNs": round(E, 3),
                       "Escalate": Esc, "Shed": Shed, "Depart": Dep})
    NEsc, EExp = np.array(NEsc, float), np.array(EExp, float)
    if len(NEsc) > 1 and NEsc.sum() > 0:
        LamHat = NEsc.sum() / EExp.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            Terms = np.where(NEsc > 0, NEsc * np.log(NEsc / (LamHat * EExp)), 0.0)
        Lrt = 2 * (Terms.sum() - (NEsc.sum() - LamHat * EExp.sum()))
        P = 1 - stats.chi2.cdf(Lrt, df=len(NEsc) - 1)
        print(f"  {Ds}: escalation-rate homogeneity LRT p = {P:.3f} "
              f"({len(NEsc)} groups, {int(NEsc.sum())} events)")

pd.DataFrame(T1Rows).to_csv(os.path.join(OutDir, "T1_SubstateFates.csv"), index=False)

# ---------------------------- Test 2 -------------------------------------------
print("\n==== T2: anomaly pass ====")
T2Rows = []
Exotic = defaultdict(int)
for Ds in Datasets:
    TailSig = defaultdict(int)
    BulkSig = defaultdict(int)
    for F in sorted(glob.glob(os.path.join(
            Root, f"Cache/Stage4_Classify/{Tag}/{Ds}/*.npz"))):
        Z = np.load(F)
        M = Z["TimeFs"] <= H * 1000
        Sp, LL, Cnt, RL = (Z["SpeciesCode"][M], Z["LogLik"][M], Z["Counts"][M],
                           Z["RuleLabel"][M])
        for SpCode, SpName in ((0, "C"), (1, "N"), (2, "O")):
            SM = Sp == SpCode
            if not SM.any():
                continue
            Thr = np.quantile(LL[SM], 0.001)
            Tail = SM & (LL <= Thr)
            for R, C4 in zip(RL[Tail], Cnt[Tail]):
                TailSig[(Ds, SpName, str(R), tuple(int(X) for X in C4))] += 1
            Idx = np.flatnonzero(SM)[:: 50]
            for R, C4 in zip(RL[Idx], Cnt[Idx]):
                BulkSig[(Ds, SpName, str(R), tuple(int(X) for X in C4))] += 1
        # direct exotic-signature scan (all frames)
        OM = Sp == 2
        Exotic[(Ds, "O-O bonded O (not O2 family)")] += int(
            ((Cnt[OM][:, 2] >= 1) & ~np.char.startswith(RL[OM].astype(str), "O2")).sum())
        CMk = Sp == 0
        Exotic[(Ds, "C with >=3 O")] += int((Cnt[CMk][:, 2] >= 3).sum())
        Exotic[(Ds, "C with >=3 C partners")] += int((Cnt[CMk][:, 0] >= 3).sum())
        NM = Sp == 1
        Exotic[(Ds, "N with any O")] += int((Cnt[NM][:, 2] >= 1).sum())
    Tot = sum(V for K, V in TailSig.items() if K[0] == Ds)
    Top = sorted(((K, V) for K, V in TailSig.items() if K[0] == Ds),
                 key=lambda E: -E[1])[:6]
    print(f"  {Ds}: lowest-0.1% tail, top signatures (of {Tot} tail frames):")
    for (D2, SpName, R, C4), V in Top:
        print(f"     {SpName} {R:12s} counts(C,N,O,Zr)={C4}: {V}")
        T2Rows.append({"Dataset": Ds, "Species": SpName, "RuleLabel": R,
                       "Counts": str(C4), "TailFrames": V})
print("  exotic-signature scan (all frames, 140 ps):")
for (Ds, Name), V in sorted(Exotic.items()):
    print(f"     {Ds:10s} {Name:28s}: {V}")
    T2Rows.append({"Dataset": Ds, "Species": "-", "RuleLabel": Name, "Counts": "-",
                   "TailFrames": V})
pd.DataFrame(T2Rows).to_csv(os.path.join(OutDir, "T2_Anomalies.csv"), index=False)
print("\nwrote", OutDir)
