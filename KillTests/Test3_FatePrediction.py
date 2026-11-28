"""Kill test 3 (the decisive one): does the GMM microstate carry fate
information BEYOND bond counts and depth? Per-frame task on ZrC Lattice_O1
occupancy: label = "escalates within the next 5 ps". Nested logistic models,
GroupKFold by atom (no leakage), AUC:
    A  bond counts (C, N, O, Zr neighbours)
    B  A + depth from the nearer slab surface (the known geometry stratifier)
    C  B + microstate one-hot
If C ~ B: the T1 heterogeneity reduces to known geometry -> layer replaceable.
If C >> B: a genuine geometric reactive-conformation signal -> reconvene.

Usage (from KillTests/, after Stages 1-5 with --drop-flicker --out-suffix nofl):
    python Test3_FatePrediction.py [dictionary tag, default ZrC]"""

import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Here = os.path.dirname(os.path.abspath(__file__))
Root = os.path.abspath(os.path.join(Here, ".."))
H = 140.0
Lx = 42.4
Tau = 5.0

Tag = sys.argv[1] if len(sys.argv) > 1 else "ZrC"
Base = os.path.join(Root, f"Cache/Stage5_Events/{Tag}/ZrC/family__nofl")
Feats, Labels, Groups, Comps = [], [], [], []
for F in sorted(glob.glob(os.path.join(Root, f"Cache/Stage4_Classify/{Tag}/ZrC/*.npz"))):
    Traj = os.path.basename(F)[:-4]
    Z = np.load(F)
    M = Z["TimeFs"] <= H * 1000
    Sp, Aid = Z["SpeciesCode"][M], Z["AtomId"][M]
    TPs, St, Cnt, Pos = (Z["TimeFs"][M] / 1000.0, Z["State"][M], Z["Counts"][M],
                         Z["Position"][M])
    FI = Z["FrameIndex"][M]
    # per-frame slab edges from Zr x's
    Depth = np.zeros(len(TPs))
    for Fr in np.unique(FI):
        FM = FI == Fr
        XZr = np.sort(Pos[FM & (Sp == 3), 0])
        Gaps = np.diff(np.concatenate([XZr, [XZr[0] + Lx]]))
        K = int(np.argmax(Gaps))
        Hi, Lo = XZr[K], XZr[(K + 1) % len(XZr)]
        X = Pos[FM, 0]
        Depth[FM] = np.minimum((X - Lo) % Lx, (Hi - X) % Lx)
    Tl = json.load(open(os.path.join(Base, "Timelines", f"{Traj}.json")))
    CM = Sp == 0
    for AKey, A in Tl["Atoms"].items():
        if A["Species"] != "C":
            continue
        Seq = [S for S in A["Timeline"] if float(S[1]) < H]
        End = min(float(Tl["LastTimePs"]), H)
        Onsets = [float(S[1]) for S in Seq]
        Stops = Onsets[1:] + [End]
        AM = CM & (Aid == int(AKey))
        if not AM.any():
            continue
        ATp = TPs[AM]
        for K, (S, T0, T1) in enumerate(zip(Seq, Onsets, Stops)):
            if S[0] != "Lattice_O1":
                continue
            Esc = K + 1 < len(Seq) and Seq[K + 1][0] == "Lattice_O2"
            In = (ATp >= T0) & (ATp < T1)
            Idx = np.flatnonzero(AM)[In]
            for I, T in zip(Idx, ATp[In]):
                Feats.append([*Cnt[I], Depth[I]])
                Labels.append(1 if (Esc and (T1 - T) <= Tau) else 0)
                Groups.append(f"{Traj}:{AKey}")
                Comps.append(int(St[I]))

X = np.array(Feats, float)
Y = np.array(Labels)
G = np.array(Groups)
C = np.array(Comps).reshape(-1, 1)
print(f"frames {len(Y)}, positives {Y.sum()} ({Y.mean():.2%}), atoms {len(set(Groups))}")

Enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(C)
Sets = {"A counts": X[:, :4],
        "B counts+depth": X,
        "C counts+depth+microstate": np.hstack([X, Enc.transform(C)])}
Cv = GroupKFold(n_splits=5)
for Name, XF in Sets.items():
    Aucs = []
    for Tr, Te in Cv.split(XF, Y, G):
        Sc = StandardScaler().fit(XF[Tr])
        Mdl = LogisticRegression(max_iter=2000, C=1.0).fit(Sc.transform(XF[Tr]), Y[Tr])
        Aucs.append(roc_auc_score(Y[Te], Mdl.predict_proba(Sc.transform(XF[Te]))[:, 1]))
    print(f"  {Name:28s}: AUC {np.mean(Aucs):.3f} ± {np.std(Aucs):.3f}")
