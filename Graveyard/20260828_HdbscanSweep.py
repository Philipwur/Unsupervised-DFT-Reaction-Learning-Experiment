"""Abandoned (2026-08-28): HDBSCAN parameter sweep on the ZrC Stage-2 scores.

For every element and setting: number of clusters, noise share, clusters with
>= 1000 members, purity against the rule labels (size-weighted max share), and the
rule-label mix of the noise. Purpose: pick Stage-3 defaults that do not dump
coherent interface regions into noise.
"""

import os
import sys
import json
import time

import numpy as np
import pandas as pd
import hdbscan

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Pipeline", "Lib"))
import Config   # noqa: E402

InDir = os.path.join(Config.CacheDir, "Stage2_Pca", "ZrC")
Scores = np.load(os.path.join(InDir, "Scores.npz"))["Scores"]
Table = pd.read_parquet(os.path.join(InDir, "Index.parquet"))
K95 = {E["Element"]: E["K95"] for E in json.load(open(os.path.join(InDir, "Summary.json")))["Elements"]}

Settings = [
    {"Name": "A eom ms25 0.5%", "Selection": "eom", "MinSamples": 25, "SizeFrac": 0.005, "Pcs": None},
    {"Name": "B eom ms10 0.5%", "Selection": "eom", "MinSamples": 10, "SizeFrac": 0.005, "Pcs": None},
    {"Name": "C eom ms5 0.5%", "Selection": "eom", "MinSamples": 5, "SizeFrac": 0.005, "Pcs": None},
    {"Name": "D leaf ms10 0.5%", "Selection": "leaf", "MinSamples": 10, "SizeFrac": 0.005, "Pcs": None},
    {"Name": "E leaf ms10 1%", "Selection": "leaf", "MinSamples": 10, "SizeFrac": 0.01, "Pcs": None},
    {"Name": "F eom ms10 0.5% 5pc", "Selection": "eom", "MinSamples": 10, "SizeFrac": 0.005, "Pcs": 5},
]

Rows = []
for Element in ["C", "O", "Zr"]:
    Idx = np.flatnonzero(Table.Species.to_numpy() == Element)
    Labels = Table.RuleLabel.to_numpy()[Idx]
    for S in Settings:
        NPcs = S["Pcs"] or int(np.clip(K95[Element], 5, 20))
        X = Scores[Idx, :NPcs].astype(np.float64)
        MinSize = max(100, int(S["SizeFrac"] * len(Idx)))
        T0 = time.perf_counter()
        Model = hdbscan.HDBSCAN(min_cluster_size=MinSize, min_samples=S["MinSamples"],
                                cluster_selection_method=S["Selection"], core_dist_n_jobs=6)
        Model.fit(X)
        L = Model.labels_
        Clustered = L >= 0
        Purity = 0.0
        Big = 0
        for C in np.unique(L[Clustered]):
            M = L == C
            Share = pd.Series(Labels[M]).value_counts(normalize=True).iloc[0]
            Purity += Share * M.sum()
            Big += int(M.sum() >= 1000)
        Purity /= max(1, Clustered.sum())
        NoiseMix = pd.Series(Labels[~Clustered]).value_counts(normalize=True)
        NoiseText = ", ".join(f"{K} {V:.2f}" for K, V in NoiseMix.head(3).items())
        Rows.append({"Element": Element, "Setting": S["Name"], "PCs": NPcs, "MinSize": MinSize,
                     "Clusters": int(L.max() + 1), "Noise": float((~Clustered).mean()),
                     "Big": Big, "Purity": Purity, "NoiseMix": NoiseText,
                     "Seconds": round(time.perf_counter() - T0)})
        print(Rows[-1], flush=True)

Out = pd.DataFrame(Rows)
with pd.option_context("display.width", 220, "display.max_colwidth", 60):
    print(Out.to_string(index=False, float_format=lambda V: f"{V:.3f}"))
Out.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "20260828_HdbscanSweep.csv"), index=False)
