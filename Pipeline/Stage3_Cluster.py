"""Stage 3: cluster the per-element PCA scores, describe every cluster by its
rule-label composition, coordination statistics and depth, and write the
environment dictionary that later stages classify against.

Default method is a full-covariance Gaussian mixture (every environment is
assigned; the component count K is the smallest K that reaches a set fraction of
the held-out log-likelihood gain over the scanned range). HDBSCAN is kept behind
--method hdbscan for comparison; on these data it leaves the diffuse interface
regions as noise (see Graveyard/20260828_HdbscanSweep.csv).

Usage (from Pipeline/):
    python Stage3_Cluster.py --tag ZrC
    python Stage3_Cluster.py --tag ZrC --k C=12,O=10,Zr=8      # fix K per element
    python Stage3_Cluster.py --tag ZrC --gain 0.90 --k-max 30
    python Stage3_Cluster.py --tag ZrC --method hdbscan --min-samples 10

Inputs : Cache/Stage2_Pca/<tag>/{Scores.npz, Index.parquet, Summary.json, Umap_<El>.npz}
Outputs: Cache/Stage3_Cluster/<tag>/
    Model_<El>.joblib   fitted model + the PC count used
    Labels.npz          Cluster (NEnv,) int32 (-1 = HDBSCAN noise), Probability (NEnv,) float32
    Clusters.csv        one row per (Element, Cluster): size, share, dominant rule label and
                        its fraction, mean NC NN NO NZr, mean depth, temperature shares, AutoName
    KSelection.json     the held-out likelihood / BIC curve per element (GMM)
Figures: Figures/Stage3_Cluster/<tag>/Umap_<El>_clusters.png, Composition_<El>.png, KCurve_<El>.png

Depth = distance (A) of the atom from the slab mid-plane along x, minimum image,
using the Zr extent of each trajectory's first learning frame. 0 = slab centre,
~6 = original surface, larger = oxide or gas.
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config      # noqa: E402
import Plotting    # noqa: E402

StageName = "Stage3_Cluster"
InputStage = "Stage2_Pca"


# ------------------------------------------------------------------ helpers ---
def AddDepth(Table):
    """Depth from the slab mid-plane, per trajectory, minimum image along x."""
    Depth = np.zeros(len(Table), dtype=np.float32)
    for (Dataset, Traj), Group in Table.groupby(["Dataset", "Traj"]):
        First = Group[Group.FrameIndex == Group.FrameIndex.min()]
        ZrX = First[First.Species == "Zr"].X.to_numpy()
        Length = Config.CellLengthX[Dataset]
        Angle = 2 * np.pi * ZrX / Length
        Centre = (np.arctan2(np.sin(Angle).mean(), np.cos(Angle).mean()) / (2 * np.pi)) * Length
        Delta = Group.X.to_numpy() - Centre
        Delta -= Length * np.round(Delta / Length)
        Depth[Group.index.to_numpy()] = np.abs(Delta)
    Table["Depth"] = Depth
    return Table


def ParseKOverride(Text):
    Out = {}
    for Item in (Text or "").split(","):
        if "=" in Item:
            El, K = Item.split("=")
            Out[El.strip()] = int(K)
    return Out


def DescribeClusters(Element, Sub, ClusterCol="Cluster"):
    """One row per cluster with composition and coordination statistics."""
    Rows = []
    Total = len(Sub)
    for ClusterId, Group in Sub.groupby(ClusterCol):
        LabelShare = Group.RuleLabel.value_counts(normalize=True)
        TempShare = Group.Temp.value_counts(normalize=True)
        Dominant = LabelShare.index[0]
        Row = {
            "Element": Element, "Cluster": int(ClusterId), "N": len(Group),
            "Share": len(Group) / Total,
            "DominantLabel": Dominant, "DominantFraction": float(LabelShare.iloc[0]),
            "Labels": "; ".join(f"{L} {F:.2f}" for L, F in LabelShare.items() if F >= 0.02),
            "MeanNC": Group.NC.mean(), "MeanNN": Group.NN.mean(),
            "MeanNO": Group.NO.mean(), "MeanNZr": Group.NZr.mean(),
            "MeanDepth": Group.Depth.mean(), "StdDepth": Group.Depth.std(),
            "MeanTimePs": Group.TimeFs.mean() / 1000.0,
            "MeanProbability": Group.Probability.mean(),
            "NTraj": Group.Traj.nunique(),
        }
        for T in Config.Temperatures:
            Row[f"Share{T}"] = float(TempShare.get(T, 0.0))
        Tag = "noise" if ClusterId < 0 else f"{ClusterId:02d}"
        Row["AutoName"] = (f"{Element}{Tag}_{Dominant}_Zr{Row['MeanNZr']:.0f}"
                           f"C{Row['MeanNC']:.0f}O{Row['MeanNO']:.0f}"
                           + (f"N{Row['MeanNN']:.0f}" if Row["MeanNN"] >= 0.5 else ""))
        Rows.append(Row)
    return pd.DataFrame(Rows).sort_values("N", ascending=False)


def CompositionFigure(Element, Desc, Sub, Path):
    """Cluster x rule-label share matrix, sequential blue, annotated."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    Clusters = Desc.Cluster.tolist()
    Labels = sorted(Sub.RuleLabel.unique())
    Matrix = np.zeros((len(Clusters), len(Labels)))
    for I, C in enumerate(Clusters):
        Share = Sub[Sub.Cluster == C].RuleLabel.value_counts(normalize=True)
        for J, L in enumerate(Labels):
            Matrix[I, J] = Share.get(L, 0.0)
    Cmap = LinearSegmentedColormap.from_list("blue", [Plotting.Surface] + Plotting.SequentialBlue)
    Fig, Ax = plt.subplots(figsize=(1.1 * len(Labels) + 3, 0.35 * len(Clusters) + 1.5))
    Ax.imshow(Matrix, cmap=Cmap, vmin=0, vmax=1, aspect="auto")
    Ax.grid(False)
    Ax.set_xticks(range(len(Labels)))
    Ax.set_xticklabels(Labels, rotation=30, ha="right")
    Ax.set_yticks(range(len(Clusters)))
    Ax.set_yticklabels([f"{R.AutoName}  (n={R.N})" for R in Desc.itertuples()], fontsize=8)
    for I in range(len(Clusters)):
        for J in range(len(Labels)):
            V = Matrix[I, J]
            if V >= 0.02:
                Ax.text(J, I, f"{V:.2f}", ha="center", va="center", fontsize=7,
                        color=Plotting.Surface if V > 0.6 else Plotting.InkPrimary)
    Ax.set_title(f"{Element}-centred clusters: share of rule labels", loc="left")
    Fig.tight_layout()
    Plotting.SavePng(Fig, Path)


def KCurveFigure(Element, Curve, KStar, Path):
    import matplotlib.pyplot as plt
    Ks = [C["K"] for C in Curve]
    Fig, Ax = plt.subplots(figsize=(5, 3.2))
    Ax.plot(Ks, [C["HeldOutLL"] for C in Curve], color=Plotting.Series[0], marker="o", markersize=3)
    Ax.axvline(KStar, color=Plotting.Baseline, linewidth=1)
    Ax.annotate(f"K = {KStar}", xy=(KStar, Ax.get_ylim()[0]), xytext=(KStar + 0.5, Ax.get_ylim()[0]),
                color=Plotting.InkSecondary, fontsize=8)
    Ax.set_xlabel("mixture components K")
    Ax.set_ylabel("held-out log-likelihood per point")
    Ax.set_title(f"{Element}: K selection", loc="left")
    Fig.tight_layout()
    Plotting.SavePng(Fig, Path)


# ------------------------------------------------------------------ methods ---
def FitGmm(X, Args, Rng, KFixed=None):
    """Return (Model, KStar, Curve). K from held-out likelihood unless KFixed."""
    from sklearn.mixture import GaussianMixture

    Curve = []
    if KFixed is None:
        NSel = min(Args.select_points, len(X))
        Pick = Rng.choice(len(X), NSel, replace=False)
        Split = int(0.7 * NSel)
        Train, Val = X[Pick[:Split]], X[Pick[Split:]]
        for K in range(Args.k_min, Args.k_max + 1):
            M = GaussianMixture(n_components=K, covariance_type="full", reg_covar=Args.reg_covar,
                                random_state=Config.Seed, n_init=1, max_iter=500)
            M.fit(Train)
            Curve.append({"K": K, "HeldOutLL": float(M.score(Val)), "BIC": float(M.bic(Train))})
        LL = np.array([C["HeldOutLL"] for C in Curve])
        Gain = LL - LL[0]
        Target = Args.gain * Gain.max()
        KStar = int(Curve[int(np.argmax(Gain >= Target))]["K"])
    else:
        KStar = KFixed
    Model = GaussianMixture(n_components=KStar, covariance_type="full", reg_covar=Args.reg_covar,
                            random_state=Config.Seed, n_init=Args.n_init, max_iter=500)
    Model.fit(X)
    return Model, KStar, Curve


def FitHdbscan(X, Args, MinSize):
    import hdbscan
    Model = hdbscan.HDBSCAN(min_cluster_size=MinSize, min_samples=Args.min_samples,
                            cluster_selection_method=Args.selection,
                            prediction_data=True, core_dist_n_jobs=Args.jobs)
    Model.fit(X)
    return Model


# ------------------------------------------------------------------- driver ---
def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC", help="Stage-2 PCA tag (the coordinate system)")
    Parser.add_argument("--fit-datasets", default="",
                        help="comma list: fit the mixture on these datasets' rows only (per-composition "
                             "dictionary in the shared coordinates); default all rows of the tag")
    Parser.add_argument("--out-tag", default=None,
                        help="output folder name under Cache/Stage3_Cluster (default: --tag)")
    Parser.add_argument("--method", default="gmm", choices=["gmm", "hdbscan"])
    Parser.add_argument("--pcs", default=None,
                        help="PCs per element: a single count for all elements, or per-element like "
                             "'C=9,N=8,O=11,Zr=5' (default: the 95 %% count from Stage 2, clamped 5..20)")
    # GMM
    Parser.add_argument("--k", default="", help="fixed K per element, e.g. C=12,O=10,Zr=8")
    Parser.add_argument("--k-min", type=int, default=2)
    Parser.add_argument("--k-max", type=int, default=24)
    Parser.add_argument("--gain", type=float, default=0.95,
                        help="pick the smallest K reaching this fraction of the held-out LL gain")
    Parser.add_argument("--select-points", type=int, default=30000)
    Parser.add_argument("--n-init", type=int, default=3)
    Parser.add_argument("--reg-covar", type=float, default=1e-5)
    # HDBSCAN
    Parser.add_argument("--min-cluster-size", type=int, default=None)
    Parser.add_argument("--min-samples", type=int, default=10)
    Parser.add_argument("--selection", default="eom", choices=["eom", "leaf"])
    Parser.add_argument("--jobs", type=int, default=6)
    Args = Parser.parse_args()

    InDir = os.path.join(Config.CacheDir, InputStage, Args.tag)
    OutTag = Args.out_tag or Args.tag
    OutDir = Config.StageCacheDir(StageName, OutTag)
    FigDir = os.path.join(Config.FiguresDir, StageName, OutTag)
    os.makedirs(FigDir, exist_ok=True)
    Rng = np.random.default_rng(Config.Seed)
    KOverride = ParseKOverride(Args.k)
    PcsOverride, GlobalPcs = {}, None
    if Args.pcs:
        if "=" in str(Args.pcs):
            PcsOverride = {P.split("=")[0].strip(): int(P.split("=")[1]) for P in str(Args.pcs).split(",") if P}
        else:
            GlobalPcs = int(Args.pcs)
    FitDatasets = [D for D in Args.fit_datasets.split(",") if D]

    T0 = time.perf_counter()
    Scores = np.load(os.path.join(InDir, "Scores.npz"))["Scores"]
    Table = pd.read_parquet(os.path.join(InDir, "Index.parquet"))
    Summary = json.load(open(os.path.join(InDir, "Summary.json")))
    K95 = {E["Element"]: E["K95"] for E in Summary["Elements"]}
    Table = AddDepth(Table)
    FitMask = Table.Dataset.isin(FitDatasets).to_numpy() if FitDatasets else np.ones(len(Table), dtype=bool)
    with open(os.path.join(OutDir, "Provenance.json"), "w") as Fh:
        json.dump({"PcaTag": Args.tag, "FitDatasets": FitDatasets or sorted(Table.Dataset.unique().tolist()),
                   "NFitRows": int(FitMask.sum()), "NAllRows": int(len(Table))}, Fh, indent=1)
    print(f"{StageName} ({Args.method}): {len(Table)} environments from {Args.tag}, "
          f"fit on {int(FitMask.sum())} rows of {FitDatasets or 'all datasets'} -> {OutTag}", flush=True)

    Cluster = np.full(len(Table), -2, dtype=np.int32)      # -2 = element not clustered
    Probability = np.zeros(len(Table), dtype=np.float32)
    Descriptions = []
    Selection = {}
    for Element in Config.Species:
        Rows = np.flatnonzero(Table.Species.to_numpy() == Element)
        FitRows = np.flatnonzero((Table.Species.to_numpy() == Element) & FitMask)
        if len(FitRows) == 0:
            continue
        NPcs = PcsOverride.get(Element) or GlobalPcs or int(np.clip(K95.get(Element, 10), 5, 20))
        NPcs = min(NPcs, Scores.shape[1])
        X = Scores[Rows, :NPcs].astype(np.float64)
        XFit = Scores[FitRows, :NPcs].astype(np.float64)
        T1 = time.perf_counter()
        if Args.method == "gmm":
            Model, KStar, Curve = FitGmm(XFit, Args, Rng, KOverride.get(Element))
            Posterior = Model.predict_proba(X)          # label every pooled row for later matching
            Labels = Posterior.argmax(axis=1)
            Prob = Posterior.max(axis=1)
            Selection[Element] = {"KStar": KStar, "NPcs": NPcs, "Curve": Curve,
                                  "Fixed": Element in KOverride}
            if Curve:
                KCurveFigure(Element, Curve, KStar, os.path.join(FigDir, f"KCurve_{Element}.png"))
            Extra = {"KStar": KStar, "Gain": Args.gain}
            print(f"  {Element}: {len(Rows)} envs, {NPcs} PCs -> GMM K = {KStar}"
                  f"{' (fixed)' if Element in KOverride else ''}, "
                  f"{time.perf_counter() - T1:.0f} s", flush=True)
        else:
            if len(FitRows) != len(Rows):
                raise SystemExit("--fit-datasets is only implemented for --method gmm")
            MinSize = Args.min_cluster_size or max(100, int(0.005 * len(Rows)))
            Model = FitHdbscan(X, Args, MinSize)
            Labels, Prob = Model.labels_, Model.probabilities_
            Extra = {"MinClusterSize": MinSize, "MinSamples": Args.min_samples,
                     "Selection": Args.selection}
            print(f"  {Element}: {len(Rows)} envs, {NPcs} PCs -> {int(Labels.max() + 1)} clusters, "
                  f"noise {(Labels < 0).mean():.1%}, {time.perf_counter() - T1:.0f} s", flush=True)
        Cluster[Rows] = Labels
        Probability[Rows] = Prob
        joblib.dump({"Model": Model, "NPcs": NPcs, "Element": Element, "Method": Args.method, **Extra},
                    os.path.join(OutDir, f"Model_{Element}.joblib"))

        # Describe and name the components on the FIT rows only, so a per-composition
        # dictionary is named from its own environments.
        InFit = np.isin(Rows, FitRows)
        Sub = Table.iloc[Rows[InFit]].copy()
        Sub["Cluster"] = Labels[InFit]
        Sub["Probability"] = Prob[InFit]
        Desc = DescribeClusters(Element, Sub)
        Descriptions.append(Desc)
        CompositionFigure(Element, Desc, Sub, os.path.join(FigDir, f"Composition_{Element}.png"))

        UmapPath = os.path.join(InDir, f"Umap_{Element}.npz")
        if os.path.exists(UmapPath):
            U = np.load(UmapPath)
            Names = {R.Cluster: R.AutoName for R in Desc.itertuples()}
            ClusterOfRow = pd.Series(Labels, index=Rows)
            LabelText = np.array([Names.get(C, f"{Element}{C:02d}_unseen") for C in ClusterOfRow.loc[U["Rows"]].to_numpy()])
            Plotting.FacetScatter(U["Embedding"], LabelText,
                                  f"{Args.tag}: {Element}-centred clusters ({Args.method}) on the Stage-2 UMAP",
                                  os.path.join(FigDir, f"Umap_{Element}_clusters.png"),
                                  Seed=Config.Seed, AxisNames=("UMAP1", "UMAP2"))

    np.savez(os.path.join(OutDir, "Labels.npz"), Cluster=Cluster, Probability=Probability)
    AllDesc = pd.concat(Descriptions, ignore_index=True)
    AllDesc.to_csv(os.path.join(OutDir, "Clusters.csv"), index=False, float_format="%.3f")
    with open(os.path.join(OutDir, "KSelection.json"), "w") as Fh:
        json.dump({"Method": Args.method, "Tag": Args.tag, "OutTag": OutTag, "FitDatasets": FitDatasets,
                   "Args": vars(Args), "Selection": Selection}, Fh, indent=1)
    Show = ["AutoName", "N", "Share", "DominantFraction", "MeanNZr", "MeanNC", "MeanNO",
            "MeanDepth", "MeanTimePs", "MeanProbability", "NTraj"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(AllDesc[Show].to_string(index=False, float_format=lambda V: f"{V:.2f}"))
    print(f"DONE {StageName} in {time.perf_counter() - T0:.0f} s -> {OutDir}", flush=True)


if __name__ == "__main__":
    Main()
