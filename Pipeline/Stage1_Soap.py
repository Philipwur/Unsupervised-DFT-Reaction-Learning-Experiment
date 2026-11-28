"""Stage 1: SOAP descriptor, bonded-neighbour counts and a rule label for every atom of
every learning frame.

Usage (from Pipeline/):
    python Stage1_Soap.py --dataset ZrC                          # all 16 trajectories
    python Stage1_Soap.py --dataset ZrC --trajectories 1273_1    # one
    python Stage1_Soap.py --dataset ZrC --jobs 6
    python Stage1_Soap.py --dataset ZrC --max-frames 5           # smoke test
    python Stage1_Soap.py --dataset ZrC --force                  # overwrite caches

Output: Cache/Stage1_Soap/<dataset>/<traj>.npz
    Soap        float32 (NEnv, NFeat)   dscribe SOAP power spectrum, species [C, N, O, Zr]
    FrameIndex  int32   (NEnv,)
    TimeFs      float64 (NEnv,)
    AtomRow     int32   (NEnv,)         row of the atom within its frame
    SpeciesCode int8    (NEnv,)         index into Config.Species
    Position    float32 (NEnv, 3)       Cartesian Angstrom, wrapped into the cell
    Counts      int8    (NEnv, 4)       bonded neighbours by species [C, N, O, Zr]
    RuleLabel   str     (NEnv,)         instantaneous Paper-1-style label, metadata only
    Meta        str                     JSON: parameters, feature layout, timings

The rule labels are NOT used to learn anything. They exist so that clusters found
later can be named and so the ZrC validation gate has something to compare against.
"""

import os
import sys
import json
import time
import argparse
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config                      # noqa: E402
import TrajectoryIO                # noqa: E402

StageName = "Stage1_Soap"


# ---------------------------------------------------------------- per frame ---
def BondedCounts(Atoms):
    """Counts[i, s] = bonded neighbours of atom i with species Config.Species[s].

    Bond criterion r < 1.5 (r_i + r_j), minimum image (ase neighbour list, periodic).
    Also returns the sorted O-O pair list (i, j, d) for O2 pairing.
    """
    from ase.neighborlist import neighbor_list

    Symbols = np.array(Atoms.get_chemical_symbols())
    I, J, D = neighbor_list("ijd", Atoms, Config.PairCutoffTable())
    Codes = np.array([Config.SpeciesIndex[S] for S in Symbols], dtype=np.int64)
    Counts = np.zeros((len(Atoms), len(Config.Species)), dtype=np.int8)
    np.add.at(Counts, (I, Codes[J]), 1)

    OOMask = (Symbols[I] == "O") & (Symbols[J] == "O") & (I < J)
    Order = np.argsort(D[OOMask])
    OOPairs = list(zip(I[OOMask][Order], J[OOMask][Order], D[OOMask][Order]))
    return Counts, OOPairs


def PairO2(NAtoms, OOPairs):
    """Shortest-first unique O-O pairing (Paper-1 rule). Returns bool InO2 per atom."""
    InO2 = np.zeros(NAtoms, dtype=bool)
    for I, J, _ in OOPairs:
        if not InO2[I] and not InO2[J]:
            InO2[I] = True
            InO2[J] = True
    return InO2


def RuleLabels(Symbols, Counts, InO2):
    """Instantaneous labels in the spirit of the Paper-1 state machine (no persistence)."""
    C, N, O, Zr = (Config.SpeciesIndex[S] for S in ("C", "N", "O", "Zr"))
    Labels = np.empty(len(Symbols), dtype="<U12")
    for K, Sym in enumerate(Symbols):
        Row = Counts[K]
        Anion = int(Row[C]) + int(Row[N])
        if Sym in ("C", "N"):
            if Anion >= 1:
                Labels[K] = "Chain"
            elif Row[Zr] <= 4:
                Labels[K] = "Displaced"
            else:
                Labels[K] = "Lattice"
        elif Sym == "O":
            if InO2[K] and Row[Zr] == 0 and Anion == 0:
                Labels[K] = "O2_gas"
            elif InO2[K]:
                Labels[K] = "O2_ads"
            elif Anion >= 1 and Row[Zr] == 0:
                Labels[K] = "O_onC"
            elif Anion >= 1:
                Labels[K] = "O_onC_Zr"
            elif Row[Zr] >= 1:
                Labels[K] = "O_scale"
            else:
                Labels[K] = "O_free"
        else:  # Zr
            Labels[K] = "Zr_ox" if Row[O] >= 2 else "Zr_carbide"
    return Labels


def MakeSoap():
    from dscribe.descriptors import SOAP
    return SOAP(species=Config.Species, periodic=True, sparse=False, dtype="float32",
                **Config.SoapParams)


def SoapLocations(Soap):
    """{'C-O': [start, stop], ...} feature slices per species pair, for later block analysis."""
    Out = {}
    for A in Config.Species:
        for B in Config.Species:
            if Config.Species.index(A) > Config.Species.index(B):
                continue
            Loc = Soap.get_location((A, B))
            Out[f"{A}-{B}"] = [int(Loc.start), int(Loc.stop)]
    return Out


# ------------------------------------------------------------- per trajectory ---
def ProcessTrajectory(Task):
    Dataset, Temp, Sim, TimeStrideFs, MaxFrames, Force = Task
    from ase import Atoms

    Traj = Config.TrajectoryName(Temp, Sim)
    OutDir = Config.Stage1CacheDir(Dataset)
    OutPath = os.path.join(OutDir, f"{Traj}.npz")
    if os.path.exists(OutPath) and not Force:
        return f"{Dataset}/{Traj}: cached, skipped"

    Soap = MakeSoap()
    T0 = time.perf_counter()
    Blocks = {K: [] for K in ("Soap", "FrameIndex", "TimeFs", "AtomRow",
                              "SpeciesCode", "Position", "Counts", "RuleLabel")}
    NFrames = 0
    LastTime = None
    for Frame in TrajectoryIO.IterateFrames(Config.TrajectoryPath(Dataset, Temp, Sim),
                                            TimeStrideFs=TimeStrideFs, MaxFrames=MaxFrames):
        Cell = Atoms(symbols=Frame["Symbols"], positions=Frame["Positions"],
                     cell=Frame["Lattice"], pbc=True)
        Cell.wrap()
        NAtoms = len(Cell)
        Counts, OOPairs = BondedCounts(Cell)
        InO2 = PairO2(NAtoms, OOPairs)
        Labels = RuleLabels(Frame["Symbols"], Counts, InO2)
        Features = Soap.create(Cell, n_jobs=1)

        Blocks["Soap"].append(Features.astype(np.float32, copy=False))
        Blocks["FrameIndex"].append(np.full(NAtoms, Frame["FrameIndex"], dtype=np.int32))
        Blocks["TimeFs"].append(np.full(NAtoms, Frame["TimeFs"], dtype=np.float64))
        Blocks["AtomRow"].append(np.arange(NAtoms, dtype=np.int32))
        Blocks["SpeciesCode"].append(
            np.array([Config.SpeciesIndex[S] for S in Frame["Symbols"]], dtype=np.int8))
        Blocks["Position"].append(Cell.get_positions().astype(np.float32))
        Blocks["Counts"].append(Counts)
        Blocks["RuleLabel"].append(Labels)
        NFrames += 1
        LastTime = Frame["TimeFs"]

    if NFrames == 0:
        return f"{Dataset}/{Traj}: NO FRAMES READ"

    Arrays = {K: np.concatenate(V, axis=0) for K, V in Blocks.items()}
    Wall = time.perf_counter() - T0
    Meta = {
        "Dataset": Dataset, "Trajectory": Traj, "Temperature_K": Temp, "Sim": Sim,
        "TimeStrideFs": TimeStrideFs, "MaxFrames": MaxFrames,
        "NFrames": NFrames, "NEnv": int(Arrays["Soap"].shape[0]),
        "NFeat": int(Arrays["Soap"].shape[1]), "LastTimeFs": LastTime,
        "Species": Config.Species, "SoapParams": Config.SoapParams,
        "SoapLocations": SoapLocations(Soap),
        "CovalentRadii": Config.CovalentRadii, "RadiusTol": Config.RadiusTol,
        "WallSeconds": round(Wall, 1),
    }
    np.savez(OutPath, Meta=json.dumps(Meta), **Arrays)

    Labels, Freq = np.unique(Arrays["RuleLabel"], return_counts=True)
    LabelText = ", ".join(f"{L} {F}" for L, F in zip(Labels, Freq))
    return (f"{Dataset}/{Traj}: {NFrames} frames to {LastTime / 1000:.1f} ps, "
            f"{Meta['NEnv']} envs x {Meta['NFeat']} feat, {Wall:.0f} s | {LabelText}")


# ------------------------------------------------------------------- driver ---
def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--dataset", default="ZrC", choices=Config.Datasets)
    Parser.add_argument("--trajectories", default="",
                        help="comma list like 873_1,1273_4 (default: all 16)")
    Parser.add_argument("--time-stride-fs", type=float, default=Config.LearnStrideFs)
    Parser.add_argument("--max-frames", type=int, default=None, help="smoke test cap")
    Parser.add_argument("--jobs", type=int, default=1)
    Parser.add_argument("--force", action="store_true", help="overwrite existing caches")
    Args = Parser.parse_args()

    Wanted = Config.ParseTrajectoryFilter(Args.trajectories)
    Tasks = [(D, T, S, Args.time_stride_fs, Args.max_frames, Args.force)
             for D, T, S in Config.AllTrajectories(Args.dataset)
             if Wanted is None or (T, S) in Wanted]

    print(f"{StageName}: {len(Tasks)} trajectories, stride {Args.time_stride_fs} fs, "
          f"{Args.jobs} workers", flush=True)
    if Args.jobs <= 1:
        for Task in Tasks:
            print(ProcessTrajectory(Task), flush=True)
    else:
        with mp.Pool(Args.jobs) as Pool:
            for Message in Pool.imap_unordered(ProcessTrajectory, Tasks):
                print(Message, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    Main()
