"""Stage 4a: classify every atom of every sampled frame against the frozen dictionary
(Stage 2 PCA + Stage 3 mixture) and give every atom a persistent identity.

Usage (from Pipeline/):
    python Stage4_Classify.py --tag ZrC --dataset ZrC --jobs 6            # 50 fs stride, 16 trajectories
    python Stage4_Classify.py --tag ZrC --dataset ZrC --trajectories 1273_1 --max-frames 200

Output: Cache/Stage4_Classify/<tag>/<dataset>/<traj>.npz, long format, one row per atom-frame:
    FrameIndex int32, TimeFs float64, AtomId int32 (persistent), AtomRow int32,
    SpeciesCode int8, State int16 (component in the element's model, -1 = no model),
    Posterior float32, LogLik float32, Position float32 (N,3), Counts int8 (N,4),
    RuleLabel str, Meta json.

Identity: per species, minimum-image Hungarian assignment between consecutive
sampled frames, gated at --identity-gate A. An unmatched current atom gets a new
AtomId (O2 injection); an unmatched previous atom vanished (gas removal). Ids are
dense integers in order of first appearance.
"""

import os
import sys
import json
import time
import argparse
import multiprocessing as mp

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config          # noqa: E402
import TrajectoryIO    # noqa: E402
from Dictionary import Dictionary            # noqa: E402
from Stage1_Soap import BondedCounts, PairO2, RuleLabels, MakeSoap   # noqa: E402

StageName = "Stage4_Classify"


class IdentityTracker:
    """Persistent atom ids across frames with changing atom counts."""

    def __init__(self, GateA):
        self.GateA = GateA
        self.NextId = 0
        self.PrevFrac = {}       # species -> (n,3) fractional
        self.PrevIds = {}        # species -> (n,) ids
        self.Appeared = 0
        self.Vanished = 0

    def Update(self, Symbols, Positions, Lattice):
        Frac = Positions @ np.linalg.inv(Lattice)
        Ids = np.empty(len(Symbols), dtype=np.int32)
        for Sym in np.unique(Symbols):
            Rows = np.flatnonzero(Symbols == Sym)
            Curr = Frac[Rows]
            if Sym not in self.PrevFrac or len(self.PrevFrac[Sym]) == 0:
                NewIds = np.arange(self.NextId, self.NextId + len(Rows), dtype=np.int32)
                self.NextId += len(Rows)
                if Sym in self.PrevFrac:
                    self.Appeared += len(Rows)
            else:
                Prev = self.PrevFrac[Sym]
                Diff = Curr[:, None, :] - Prev[None, :, :]
                Diff -= np.round(Diff)
                Dist = np.linalg.norm(Diff @ Lattice, axis=2)
                R, C = linear_sum_assignment(Dist)
                NewIds = np.full(len(Rows), -1, dtype=np.int32)
                Matched = Dist[R, C] <= self.GateA
                NewIds[R[Matched]] = self.PrevIds[Sym][C[Matched]]
                Unmatched = np.flatnonzero(NewIds < 0)
                NewIds[Unmatched] = np.arange(self.NextId, self.NextId + len(Unmatched))
                self.NextId += len(Unmatched)
                self.Appeared += len(Unmatched)
                self.Vanished += len(Prev) - int(Matched.sum())
            Ids[Rows] = NewIds
            self.PrevFrac[Sym] = Curr
            self.PrevIds[Sym] = NewIds
        for Sym in list(self.PrevFrac):
            if Sym not in set(Symbols):
                self.Vanished += len(self.PrevFrac[Sym])
                self.PrevFrac[Sym] = np.zeros((0, 3))
                self.PrevIds[Sym] = np.zeros(0, dtype=np.int32)
        return Ids


def ProcessTrajectory(Task):
    Tag, Dataset, Temp, Sim, StrideFs, MaxFrames, GateA, Force = Task
    from ase import Atoms

    Traj = Config.TrajectoryName(Temp, Sim)
    OutDir = Config.StageCacheDir(StageName, os.path.join(Tag, Dataset))
    OutPath = os.path.join(OutDir, f"{Traj}.npz")
    if os.path.exists(OutPath) and not Force:
        return f"{Dataset}/{Traj}: cached, skipped"

    Dict = Dictionary(Tag)
    Soap = MakeSoap()
    Tracker = IdentityTracker(GateA)
    Blocks = {K: [] for K in ("FrameIndex", "TimeFs", "AtomId", "AtomRow", "SpeciesCode",
                              "State", "Posterior", "LogLik", "Position", "Counts", "RuleLabel")}
    T0 = time.perf_counter()
    NFrames = 0
    LastTime = None
    for Frame in TrajectoryIO.IterateFrames(Config.TrajectoryPath(Dataset, Temp, Sim),
                                            TimeStrideFs=StrideFs, MaxFrames=MaxFrames):
        Symbols = Frame["Symbols"]
        Cell = Atoms(symbols=Symbols, positions=Frame["Positions"], cell=Frame["Lattice"], pbc=True)
        Cell.wrap()
        NAtoms = len(Cell)
        Ids = Tracker.Update(Symbols, Cell.get_positions(), Frame["Lattice"])
        Counts, OOPairs = BondedCounts(Cell)
        InO2 = PairO2(NAtoms, OOPairs)
        Labels = RuleLabels(Symbols, Counts, InO2)
        Features = Soap.create(Cell, n_jobs=1)

        State = np.full(NAtoms, -1, dtype=np.int16)
        Posterior = np.zeros(NAtoms, dtype=np.float32)
        LogLik = np.zeros(NAtoms, dtype=np.float32)
        for Element in np.unique(Symbols):
            Rows = np.flatnonzero(Symbols == Element)
            State[Rows], Posterior[Rows], LogLik[Rows] = Dict.Classify(Element, Features[Rows])

        Blocks["FrameIndex"].append(np.full(NAtoms, Frame["FrameIndex"], dtype=np.int32))
        Blocks["TimeFs"].append(np.full(NAtoms, Frame["TimeFs"], dtype=np.float64))
        Blocks["AtomId"].append(Ids)
        Blocks["AtomRow"].append(np.arange(NAtoms, dtype=np.int32))
        Blocks["SpeciesCode"].append(np.array([Config.SpeciesIndex[S] for S in Symbols], dtype=np.int8))
        Blocks["State"].append(State)
        Blocks["Posterior"].append(Posterior)
        Blocks["LogLik"].append(LogLik)
        Blocks["Position"].append(Cell.get_positions().astype(np.float32))
        Blocks["Counts"].append(Counts)
        Blocks["RuleLabel"].append(Labels)
        NFrames += 1
        LastTime = Frame["TimeFs"]

    if NFrames == 0:
        return f"{Dataset}/{Traj}: NO FRAMES READ"
    Arrays = {K: np.concatenate(V, axis=0) for K, V in Blocks.items()}
    Wall = time.perf_counter() - T0
    Meta = {"Tag": Tag, "Dataset": Dataset, "Trajectory": Traj, "Temperature_K": Temp, "Sim": Sim,
            "TimeStrideFs": StrideFs, "MaxFrames": MaxFrames, "NFrames": NFrames,
            "LastTimeFs": LastTime, "IdentityGateA": GateA, "NAtomIds": int(Tracker.NextId),
            "Appeared": int(Tracker.Appeared), "Vanished": int(Tracker.Vanished),
            "Elements": Dict.Elements, "Method": Dict.Method,
            "NStates": {E: Dict.NStates(E) for E in Dict.Elements}, "WallSeconds": round(Wall, 1)}
    np.savez(OutPath, Meta=json.dumps(Meta), **Arrays)
    return (f"{Dataset}/{Traj}: {NFrames} frames to {LastTime / 1000:.1f} ps, {len(Arrays['State'])} rows, "
            f"{Tracker.NextId} ids (+{Tracker.Appeared} appeared, -{Tracker.Vanished} vanished), {Wall:.0f} s")


def Main():
    Parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="ZrC", help="dictionary (Stage 2/3 output folder)")
    Parser.add_argument("--dataset", default="ZrC", choices=Config.Datasets)
    Parser.add_argument("--trajectories", default="")
    Parser.add_argument("--time-stride-fs", type=float, default=50.0)
    Parser.add_argument("--max-frames", type=int, default=None)
    Parser.add_argument("--identity-gate", type=float, default=2.0)
    Parser.add_argument("--jobs", type=int, default=1)
    Parser.add_argument("--force", action="store_true")
    Args = Parser.parse_args()

    Wanted = Config.ParseTrajectoryFilter(Args.trajectories)
    Tasks = [(Args.tag, D, T, S, Args.time_stride_fs, Args.max_frames, Args.identity_gate, Args.force)
             for D, T, S in Config.AllTrajectories(Args.dataset)
             if Wanted is None or (T, S) in Wanted]
    print(f"{StageName}: dictionary {Args.tag}, {len(Tasks)} trajectories of {Args.dataset}, "
          f"stride {Args.time_stride_fs} fs, {Args.jobs} workers", flush=True)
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
