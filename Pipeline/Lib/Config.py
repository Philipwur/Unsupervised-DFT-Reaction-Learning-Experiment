"""Central configuration for the ReactionDiscovery pipeline.

Import from any stage script with

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
    import Config

All identifiers are PascalCase (project convention).
"""

import os

import numpy as np

LibDir = os.path.dirname(os.path.abspath(__file__))
PipelineDir = os.path.dirname(LibDir)
ProjectDir = os.path.dirname(PipelineDir)            # repository root
# Raw trajectories are read-only input. Default <repo>/Data/datasets, or set RD_DATA_DIR.
DatasetsDir = os.environ.get("RD_DATA_DIR", os.path.join(ProjectDir, "Data", "datasets"))
CacheDir = os.path.join(ProjectDir, "Cache")
FiguresDir = os.path.join(ProjectDir, "Figures")

# To add a composition: list it here and give its cell lengths below. The pipeline was
# written to take nitrogen-containing cells as well, hence the N channel in Species.
Datasets = ["ZrC"]
Temperatures = [873, 973, 1073, 1273]
SimIndices = [1, 2, 3, 4]

# One descriptor layout for every dataset: the N channel is empty in ZrC.
Species = ["C", "N", "O", "Zr"]
SpeciesIndex = {Sym: I for I, Sym in enumerate(Species)}

# Paper-1 bond criterion.
CovalentRadii = {"C": 0.77, "N": 0.71, "O": 0.66, "Zr": 1.45}
RadiusTol = 1.5

Seed = int(os.environ.get("RD_SEED", 20260715))   # env override for seed-stability sweeps only

# Cell length along x (gas axis) per dataset, first frame, for depth coordinates.
# Varies by < 0.02 A along a run (NVT), so a constant is adequate for binning.
CellLengthX = {"ZrC": 42.40}
# All three cell edge lengths (near-orthogonal cells, tilt < 2e-3), for minimum-image distances.
CellLengths = {"ZrC": (42.40, 9.47, 9.47)}


def MinimumImage(Delta, Dataset):
    """Wrap displacement vectors (..., 3) into the minimum image of the dataset's cell."""
    L = np.asarray(CellLengths[Dataset])
    return Delta - L * np.round(Delta / L)

# Stage 1 descriptor settings (decision 2026-08-28). The environment may
# override them for sensitivity sweeps (SweepDescriptor.py): RD_SOAP_RCUT, RD_SOAP_SIGMA,
# RD_SOAP_NMAX, RD_SOAP_LMAX. RD_SOAP_VARIANT names a separate Stage-1 cache folder
# (Cache/Stage1_Soap__<variant>/) so the production caches are never overwritten; every
# later stage is separated by its own tag.
SoapParams = {"r_cut": float(os.environ.get("RD_SOAP_RCUT", 5.0)),
              "n_max": int(os.environ.get("RD_SOAP_NMAX", 6)),
              "l_max": int(os.environ.get("RD_SOAP_LMAX", 4)),
              "sigma": float(os.environ.get("RD_SOAP_SIGMA", 0.5))}
Stage1Variant = os.environ.get("RD_SOAP_VARIANT", "")
LearnStrideFs = 1000.0        # 1 ps between learning frames


def Stage1CacheDir(Dataset, Create=True):
    """Cache/Stage1_Soap[__<variant>]/<dataset>; the only stage folder without a tag."""
    Path = os.path.join(CacheDir, "Stage1_Soap" + (f"__{Stage1Variant}" if Stage1Variant else ""), Dataset)
    if Create:
        os.makedirs(Path, exist_ok=True)
    return Path


def PairCutoff(SymA, SymB):
    """Bond cutoff in Angstrom for a species pair under the Paper-1 criterion."""
    return (CovalentRadii[SymA] + CovalentRadii[SymB]) * RadiusTol


def PairCutoffTable():
    """{(SymA, SymB): cutoff} for every ordered pair (ase neighbour lists want both orders)."""
    return {(A, B): PairCutoff(A, B) for A in Species for B in Species}


def TrajectoryName(Temp, Sim):
    return f"{Temp}_{Sim}"


def TrajectoryPath(Dataset, Temp, Sim):
    return os.path.join(DatasetsDir, Dataset, f"{TrajectoryName(Temp, Sim)}.xyz")


def RateAnalysisPath(Dataset, Temp, Sim):
    return os.path.join(DatasetsDir, Dataset, f"RateAnalysis_{TrajectoryName(Temp, Sim)}.csv")


def AllTrajectories(Dataset=None):
    """(Dataset, Temp, Sim) tuples; all datasets when Dataset is None."""
    Wanted = Datasets if Dataset is None else [Dataset]
    return [(D, T, S) for D in Wanted for T in Temperatures for S in SimIndices]


def ParseTrajectoryFilter(Text):
    """'873_1,1273_4' -> {(873, 1), (1273, 4)}; empty text -> None (no filter)."""
    Text = (Text or "").strip()
    if not Text:
        return None
    Out = set()
    for Item in Text.split(","):
        Item = Item.strip()
        if not Item:
            continue
        Temp, Sim = Item.split("_")
        Out.add((int(Temp), int(Sim)))
    return Out


def StageCacheDir(StageName, Dataset=None):
    Path = os.path.join(CacheDir, StageName)
    if Dataset is not None:
        Path = os.path.join(Path, Dataset)
    os.makedirs(Path, exist_ok=True)
    return Path
