"""Compare event signatures across datasets under one dictionary: which reaction
classes appear in ZrCN that ZrC never shows, and how do shared classes shift?

Counts are taken from Events.parquet up to --horizon-ps (default 140, the ZrC
window) so datasets with longer runs are compared on equal time. Rates are events
per cell per 100 ps at each temperature.

Usage (from Pipeline/):
    python CompareSignatures.py --tag Pooled --level family
    python CompareSignatures.py --tag Pooled --min-events 5

Outputs: Cache/Stage5_Events/<tag>/Compare_<level>.csv
    one row per signature: counts per dataset (all T), counts per dataset x T,
    Novel = present in a ZrCN dataset with >= --min-events events and absent in ZrC.
"""

import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="Pooled")
    Parser.add_argument("--tag-pattern", default=None,
                        help="per-dataset tag, e.g. PerComp_{dataset}; overrides --tag")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Parser.add_argument("--min-events", type=int, default=5)
    Parser.add_argument("--reference", default="ZrC")
    Args = Parser.parse_args()
    OutTag = Args.tag_pattern.replace("_{dataset}", "").replace("{dataset}", "X") if Args.tag_pattern else Args.tag

    def TagOf(Dataset):
        return Args.tag_pattern.format(dataset=Dataset) if Args.tag_pattern else Args.tag

    Frames = []
    for Dataset in Config.Datasets:
        Path = os.path.join(Config.CacheDir, "Stage5_Events", TagOf(Dataset), Dataset, Args.level, "Events.parquet")
        if not os.path.exists(Path):
            print(f"  {Dataset}: no Events.parquet, skipped")
            continue
        E = pd.read_parquet(Path)
        E = E[E.OnsetPs <= Args.horizon_ps]
        Frames.append(E)
    Events = pd.concat(Frames, ignore_index=True)
    Datasets = [D for D in Config.Datasets if D in set(Events.Dataset)]

    Table = Events.groupby(["Signature", "Dataset"]).size().unstack(fill_value=0)
    Table = Table.reindex(columns=Datasets, fill_value=0)
    Table.columns = [f"N_{D}" for D in Datasets]
    ByTemp = Events.groupby(["Signature", "Dataset", "Temp"]).size().unstack(["Dataset", "Temp"], fill_value=0)
    ByTemp.columns = [f"{D}_{T}" for D, T in ByTemp.columns]
    Table = Table.join(ByTemp)
    Table["Total"] = Table[[f"N_{D}" for D in Datasets]].sum(axis=1)
    Table["Reversed"] = Events.groupby("Signature").Reversed.mean()
    Table["MeanAtoms"] = Events.groupby("Signature").NAtoms.mean()
    Table["HasN"] = Table.index.str.contains("N:") | Table.index.str.contains("N")
    Ref = f"N_{Args.reference}"
    Others = [f"N_{D}" for D in Datasets if D != Args.reference]
    if Ref in Table.columns and Others:
        Table["Novel"] = (Table[Ref] == 0) & (Table[Others].max(axis=1) >= Args.min_events)
    else:
        print(f"reference {Args.reference} or a comparison dataset is missing; novelty not evaluated")
        Table["Novel"] = False
    Table = Table.sort_values("Total", ascending=False)

    OutDir = os.path.join(Config.CacheDir, "Stage5_Events", OutTag)
    os.makedirs(OutDir, exist_ok=True)
    Table.to_csv(os.path.join(OutDir, f"Compare_{Args.level}.csv"), float_format="%.3f")

    Novel = Table[Table.Novel].copy()
    print(f"{len(Table)} signatures, {len(Novel)} absent from {Args.reference} with >= {Args.min_events} "
          f"events elsewhere (horizon {Args.horizon_ps} ps)\n")
    Show = ["Total"] + [f"N_{D}" for D in Datasets] + ["Reversed", "MeanAtoms"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 100, "display.max_rows", 80):
        print("== candidates (novel vs reference) ==")
        Novel.index = Novel.index.str.slice(0, 95)
        print(Novel[Show].head(50).to_string(float_format=lambda V: f"{V:.2f}"))
        print("\n== most frequent shared classes ==")
        Shared = Table[(Table[Ref] > 0)].copy() if Ref in Table.columns else Table.copy()
        Shared.index = Shared.index.str.slice(0, 95)
        print(Shared[Show].head(30).to_string(float_format=lambda V: f"{V:.2f}"))


if __name__ == "__main__":
    Main()
