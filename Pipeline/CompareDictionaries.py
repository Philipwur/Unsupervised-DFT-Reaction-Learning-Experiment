"""Match the components of two dictionaries that share PCA coordinates.

Both Stage-3 runs label every row of the shared learning set (Cache/Stage2_Pca/<PcaTag>/
Index.parquet), so a contingency table between their component labels says which
component of B is which component of A. For every B component: its best A partner (the
A component holding most of B's rows), the share that goes there, the Jaccard overlap,
and a status: "matched" (mutual best partners, Jaccard >= --jaccard), "split" (B goes
mostly into an A component whose best partner is another B component), or "new" (no A
component holds half of B's rows). Family names of both sides are listed so name
agreement can be checked as well.

Usage (from Pipeline/):
    python CompareDictionaries.py --a Pooled --b PerComp_ZrC --rows ZrC
    python CompareDictionaries.py --a PerComp_ZrC --b PerComp_ZrCN_0.5 --rows ZrCN_0.5
    python CompareDictionaries.py --a ZrC --b Pooled            # fails: different PCA tags

--rows restricts the comparison to the rows of one dataset (default: all rows).
Output: Cache/Stage3_Cluster/<b>/Match_vs_<a>[_rows].csv and a printed summary.
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402
from Stage5_Events import FamilyName    # noqa: E402


def LoadDictionary(Tag):
    Dir = os.path.join(Config.CacheDir, "Stage3_Cluster", Tag)
    Prov = json.load(open(os.path.join(Dir, "Provenance.json"))) if os.path.exists(os.path.join(Dir, "Provenance.json")) else {"PcaTag": Tag}
    Labels = np.load(os.path.join(Dir, "Labels.npz"))["Cluster"]
    Clusters = pd.read_csv(os.path.join(Dir, "Clusters.csv"))
    Names = {}
    for R in Clusters.itertuples():
        Names[(R.Element, int(R.Cluster))] = FamilyName(R.Element, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO)
    Sizes = {(R.Element, int(R.Cluster)): int(R.N) for R in Clusters.itertuples()}
    return {"Tag": Tag, "PcaTag": Prov["PcaTag"], "Labels": Labels, "Names": Names, "Sizes": Sizes}


def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--a", required=True, help="reference dictionary tag")
    Parser.add_argument("--b", required=True, help="dictionary to match against the reference")
    Parser.add_argument("--rows", default=None, help="restrict to rows of this dataset")
    Parser.add_argument("--jaccard", type=float, default=0.5)
    Args = Parser.parse_args()

    A, B = LoadDictionary(Args.a), LoadDictionary(Args.b)
    if A["PcaTag"] != B["PcaTag"]:
        raise SystemExit(f"different PCA coordinates: {Args.a} uses {A['PcaTag']}, {Args.b} uses {B['PcaTag']}")
    Table = pd.read_parquet(os.path.join(Config.CacheDir, "Stage2_Pca", A["PcaTag"], "Index.parquet"))
    Mask = np.ones(len(Table), dtype=bool) if Args.rows is None else (Table.Dataset == Args.rows).to_numpy()

    Rows = []
    for Element in Config.Species:
        Sel = Mask & (Table.Species.to_numpy() == Element) & (A["Labels"] >= 0) & (B["Labels"] >= 0)
        if Sel.sum() == 0:
            continue
        La, Lb = A["Labels"][Sel], B["Labels"][Sel]
        Cont = pd.crosstab(Lb, La)                        # rows: B components, cols: A components
        BestAForB = Cont.idxmax(axis=1)
        BestBForA = Cont.idxmax(axis=0)
        for CompB in Cont.index:
            NB = int(Cont.loc[CompB].sum())
            CompA = int(BestAForB[CompB])
            NA = int(Cont[CompA].sum())
            Inter = int(Cont.loc[CompB, CompA])
            Share = Inter / NB
            Jaccard = Inter / (NA + NB - Inter)
            Mutual = int(BestBForA[CompA]) == CompB
            if Share < 0.5:
                Status = "new"
            elif Mutual and Jaccard >= Args.jaccard:
                Status = "matched"
            elif Mutual:
                Status = "matched-loose"
            else:
                Status = "split"
            Rows.append({"Element": Element, "B": f"{Element}{CompB:02d}", "B_Family": B["Names"].get((Element, CompB), "?"),
                         "N_B": NB, "A": f"{Element}{CompA:02d}", "A_Family": A["Names"].get((Element, CompA), "?"),
                         "Share": Share, "Jaccard": Jaccard, "Status": Status,
                         "SameFamily": B["Names"].get((Element, CompB)) == A["Names"].get((Element, CompA))})
    Out = pd.DataFrame(Rows).sort_values(["Element", "N_B"], ascending=[True, False])
    Suffix = f"_{Args.rows}" if Args.rows else ""
    Path = os.path.join(Config.CacheDir, "Stage3_Cluster", Args.b, f"Match_vs_{Args.a}{Suffix}.csv")
    Out.to_csv(Path, index=False, float_format="%.3f")

    print(f"{Args.b} against {Args.a} on rows of {Args.rows or 'all datasets'} (shared PCA {A['PcaTag']})")
    for Element, G in Out.groupby("Element"):
        Counts = G.Status.value_counts().to_dict()
        Agree = G[G.Status.str.startswith("matched")].SameFamily.mean() if (G.Status.str.startswith("matched")).any() else float("nan")
        print(f"  {Element}: {len(G)} components in {Args.b}: {Counts}; family name agrees for {Agree:.0%} of matched")
    New = Out[Out.Status.isin(["new", "split"])]
    if len(New):
        print("\n== components of B without a clean partner in A ==")
        with pd.option_context("display.width", 200):
            print(New[["B", "B_Family", "N_B", "A", "A_Family", "Share", "Jaccard", "Status"]].to_string(index=False, float_format=lambda V: f"{V:.2f}"))
    print(f"wrote {Path}")


if __name__ == "__main__":
    Main()
