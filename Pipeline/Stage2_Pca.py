"""Stage 2: one frozen PCA map per central element, fitted ONCE on the pooled,
trajectory-stratified learning set, then applied to every Stage-1 environment.

Usage (from Pipeline/):
    python Stage2_Pca.py --datasets ZrC --tag ZrC                 # validation-gate fit
    python Stage2_Pca.py --datasets ZrC,ZrCN_0.25,ZrCN_0.5 --tag Pooled
    python Stage2_Pca.py --datasets ZrC --tag ZrC --umap          # add UMAP pictures (eyes only)

Inputs : Cache/Stage1_Soap/<dataset>/<traj>.npz
Outputs: Cache/Stage2_Pca/<tag>/
    Model_<El>.npz     Mean, Components (K, NFeat), ExplainedVarianceRatio, NFit, Meta(json)
    Scores.npz         Scores (NEnv, K) float32 in the element's own PCA basis
    Index.parquet      one row per environment, aligned with Scores rows:
                       Dataset, Traj, Temp, Sim, FrameIndex, TimeFs, AtomRow, Species,
                       RuleLabel, NC, NN, NO, NZr, X, Y, Z
Figures: Figures/Stage2_Pca/<tag>/Scree_<El>.png, PC12_<El>.png, [Umap_<El>.png]

Preprocessing: each SOAP vector is L2-normalised (cosine geometry, the usual SOAP
kernel), then PCA centres it. No per-feature scaling.
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config      # noqa: E402
import Plotting    # noqa: E402

StageName = "Stage2_Pca"
InputStage = "Stage1_Soap"


def LoadStage1(Datasets):
    """Concatenate every Stage-1 npz of the requested datasets."""
    Soaps, Index = [], []
    for Dataset in Datasets:
        Dir = Config.Stage1CacheDir(Dataset, Create=False)
        for Temp in Config.Temperatures:
            for Sim in Config.SimIndices:
                Traj = Config.TrajectoryName(Temp, Sim)
                Path = os.path.join(Dir, f"{Traj}.npz")
                if not os.path.exists(Path):
                    print(f"  missing {Dataset}/{Traj}, skipped", flush=True)
                    continue
                Z = np.load(Path)
                N = Z["Soap"].shape[0]
                Soaps.append(Z["Soap"])
                Index.append(pd.DataFrame({
                    "Dataset": Dataset, "Traj": Traj, "Temp": Temp, "Sim": Sim,
                    "FrameIndex": Z["FrameIndex"], "TimeFs": Z["TimeFs"],
                    "AtomRow": Z["AtomRow"],
                    "Species": np.array(Config.Species)[Z["SpeciesCode"]],
                    "RuleLabel": Z["RuleLabel"],
                    "NC": Z["Counts"][:, 0], "NN": Z["Counts"][:, 1],
                    "NO": Z["Counts"][:, 2], "NZr": Z["Counts"][:, 3],
                    "X": Z["Position"][:, 0], "Y": Z["Position"][:, 1], "Z": Z["Position"][:, 2],
                }))
                print(f"  loaded {Dataset}/{Traj}: {N} envs", flush=True)
    Soap = np.concatenate(Soaps, axis=0)
    Table = pd.concat(Index, ignore_index=True)
    return Soap, Table


def L2Normalise(X):
    Norm = np.linalg.norm(X, axis=1, keepdims=True)
    Norm[Norm == 0] = 1.0
    return X / Norm


def StratifiedFitRows(Table, Element, PerTrajCap, Rng):
    """Row indices used to FIT the map: at most PerTrajCap per trajectory for this element."""
    Rows = []
    Sub = Table[Table.Species == Element]
    for (_, _), Group in Sub.groupby(["Dataset", "Traj"]):
        Idx = Group.index.to_numpy()
        if PerTrajCap is not None and len(Idx) > PerTrajCap:
            Idx = Rng.choice(Idx, PerTrajCap, replace=False)
        Rows.append(Idx)
    return np.sort(np.concatenate(Rows)) if Rows else np.array([], dtype=int)


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--datasets", default="ZrC", help="comma list")
    Parser.add_argument("--tag", default=None, help="output folder name (default: datasets joined)")
    Parser.add_argument("--n-components", type=int, default=50)
    Parser.add_argument("--per-traj-cap", type=int, default=None,
                        help="max fit environments per trajectory per element (default all)")
    Parser.add_argument("--umap", action="store_true")
    Parser.add_argument("--umap-pcs", type=int, default=20)
    Parser.add_argument("--umap-points", type=int, default=20000)
    Args = Parser.parse_args()

    from sklearn.decomposition import PCA

    Datasets = [D for D in Args.datasets.split(",") if D]
    Tag = Args.tag or "_".join(Datasets)
    OutDir = Config.StageCacheDir(StageName, Tag)
    FigDir = os.path.join(Config.FiguresDir, StageName, Tag)
    os.makedirs(FigDir, exist_ok=True)
    Rng = np.random.default_rng(Config.Seed)

    print(f"{StageName}: datasets {Datasets} -> {Tag}", flush=True)
    T0 = time.perf_counter()
    Soap, Table = LoadStage1(Datasets)
    print(f"  {len(Table)} environments x {Soap.shape[1]} features loaded in "
          f"{time.perf_counter() - T0:.0f} s", flush=True)
    Soap = L2Normalise(Soap)

    Scores = np.zeros((len(Table), Args.n_components), dtype=np.float32)
    Summary = []
    for Element in Config.Species:
        AllRows = np.flatnonzero(Table.Species.to_numpy() == Element)
        if len(AllRows) == 0:
            print(f"  {Element}: no environments", flush=True)
            continue
        FitRows = StratifiedFitRows(Table, Element, Args.per_traj_cap, Rng)
        K = min(Args.n_components, len(FitRows) - 1, Soap.shape[1])
        Model = PCA(n_components=K, svd_solver="randomized", random_state=Config.Seed)
        T1 = time.perf_counter()
        Model.fit(Soap[FitRows])
        Scores[AllRows, :K] = Model.transform(Soap[AllRows]).astype(np.float32)
        Cum = np.cumsum(Model.explained_variance_ratio_)
        K90, K95, K99 = (int(np.searchsorted(Cum, M) + 1) for M in (0.90, 0.95, 0.99))
        Summary.append((Element, len(AllRows), len(FitRows), K90, K95, K99))
        print(f"  {Element}: fit on {len(FitRows)} of {len(AllRows)} envs, "
              f"{K} comps, 90/95/99 % at {K90}/{K95}/{K99}, "
              f"{time.perf_counter() - T1:.0f} s", flush=True)

        Meta = {"Element": Element, "Datasets": Datasets, "NFit": int(len(FitRows)),
                "NAll": int(len(AllRows)), "NComponents": K, "PerTrajCap": Args.per_traj_cap,
                "L2Normalised": True, "Seed": Config.Seed,
                "K90": K90, "K95": K95, "K99": K99, "SoapParams": Config.SoapParams}
        np.savez(os.path.join(OutDir, f"Model_{Element}.npz"),
                 Mean=Model.mean_.astype(np.float32),
                 Components=Model.components_.astype(np.float32),
                 ExplainedVarianceRatio=Model.explained_variance_ratio_,
                 SingularValues=Model.singular_values_,
                 Meta=json.dumps(Meta))

        Labels = Table.RuleLabel.to_numpy()[AllRows]
        Plotting.ScreePlot(Model.explained_variance_ratio_,
                           f"{Tag}: {Element}-centred SOAP, PCA scree",
                           os.path.join(FigDir, f"Scree_{Element}.png"))
        Plotting.FacetScatter(Scores[AllRows, :2], Labels,
                              f"{Tag}: {Element}-centred environments, PC1 vs PC2, by rule label",
                              os.path.join(FigDir, f"PC12_{Element}.png"), Seed=Config.Seed)

        if Args.umap:
            import umap
            Pick = AllRows if len(AllRows) <= Args.umap_points else \
                Rng.choice(AllRows, Args.umap_points, replace=False)
            Local = np.searchsorted(AllRows, Pick)
            T2 = time.perf_counter()
            Reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=Config.Seed)
            Emb = Reducer.fit_transform(Scores[Pick, :min(Args.umap_pcs, K)])
            np.savez(os.path.join(OutDir, f"Umap_{Element}.npz"),
                     Rows=Pick.astype(np.int64), Embedding=Emb.astype(np.float32))
            Plotting.FacetScatter(Emb, Labels[Local],
                                  f"{Tag}: {Element}-centred environments, UMAP of first "
                                  f"{min(Args.umap_pcs, K)} PCs (visualisation only)",
                                  os.path.join(FigDir, f"Umap_{Element}.png"),
                                  Seed=Config.Seed, AxisNames=("UMAP1", "UMAP2"))
            print(f"    UMAP {Element}: {len(Pick)} points, {time.perf_counter() - T2:.0f} s",
                  flush=True)

    np.savez(os.path.join(OutDir, "Scores.npz"), Scores=Scores)
    Table.to_parquet(os.path.join(OutDir, "Index.parquet"), index=False)
    with open(os.path.join(OutDir, "Summary.json"), "w") as Fh:
        json.dump({"Datasets": Datasets, "Tag": Tag, "NEnv": int(len(Table)),
                   "NComponents": Args.n_components, "PerTrajCap": Args.per_traj_cap,
                   "Elements": [{"Element": E, "NAll": A, "NFit": F, "K90": a, "K95": b, "K99": c}
                                for E, A, F, a, b, c in Summary]}, Fh, indent=2)
    print(f"DONE {StageName} in {time.perf_counter() - T0:.0f} s -> {OutDir}", flush=True)


if __name__ == "__main__":
    Main()
