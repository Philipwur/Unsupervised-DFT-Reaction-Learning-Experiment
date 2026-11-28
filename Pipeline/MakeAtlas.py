"""Write a draft cluster atlas (markdown) for a dictionary from Stage-3 Clusters.csv,
one table per element, sorted by size, with the family name Stage 5 will use.
The "Reading" column is left empty for hand editing.

Usage (from Pipeline/):
    python MakeAtlas.py --tag Pooled          -> Notes/ClusterAtlas_Pooled_auto.md
"""

import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402
from Stage5_Events import FamilyName    # noqa: E402


def Main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--tag", default="Pooled")
    Args = Parser.parse_args()
    Clusters = pd.read_csv(os.path.join(Config.CacheDir, "Stage3_Cluster", Args.tag, "Clusters.csv"))
    Lines = [f"# Cluster atlas, {Args.tag} dictionary (auto draft)", "",
             f"Source: `Cache/Stage3_Cluster/{Args.tag}/Clusters.csv`. Depth = distance from the slab",
             "mid-plane (Å). Share columns = fraction of the component's environments per dataset",
             "(from the Labels column of the temperature shares this is per temperature). Family =",
             "the state name Stage 5 uses. Reading column is for hand editing.", ""]
    for Element in Config.Species:
        Sub = Clusters[Clusters.Element == Element].sort_values("N", ascending=False)
        if len(Sub) == 0:
            continue
        Lines.append(f"## {Element} (K = {len(Sub)})")
        Lines.append("")
        Lines.append("| Component | N | Share | Dominant label | Zr | C | N | O | Depth | Mean t (ps) | "
                     "873 | 973 | 1073 | 1273 | Family | Reading |")
        Lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for R in Sub.itertuples():
            Family = FamilyName(R.Element, R.DominantLabel, R.MeanNZr, R.MeanNC, R.MeanNN, R.MeanNO)
            Lines.append(f"| {R.Element}{R.Cluster:02d} | {R.N} | {R.Share:.2f} | {R.DominantLabel} "
                         f"({R.DominantFraction:.2f}) | {R.MeanNZr:.1f} | {R.MeanNC:.1f} | {R.MeanNN:.1f} | "
                         f"{R.MeanNO:.1f} | {R.MeanDepth:.1f} | {R.MeanTimePs:.0f} | {R.Share873:.2f} | "
                         f"{R.Share973:.2f} | {R.Share1073:.2f} | {R.Share1273:.2f} | {Family} | |")
        Lines.append("")
    Path = os.path.join(Config.ProjectDir, "Notes", f"ClusterAtlas_{Args.tag}_auto.md")
    with open(Path, "w", encoding="utf-8") as Fh:
        Fh.write("\n".join(Lines))
    print(f"wrote {Path}")


if __name__ == "__main__":
    Main()
