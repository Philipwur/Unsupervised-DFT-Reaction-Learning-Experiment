"""Streaming reader for the SGUSCHI oxidation trajectories.

Handles both comment-line styles found in the raw files (verified 2026-08-28):

    Frame 12 Lattice="a11 ... a33" Step=12 Time=8.800000                (ZrC main block)
    Lattice="a11 ... a33" Properties=species:S:1:pos:R:3 pbc="T T T" Time=138905.0 Step=127922 ...
                                                                         (ZrC resumed tail, all ZrCN)

Never loads a file whole (1 GB each). Frames are selected on TIME, not on frame
index: the frame index is not the MD step, the step size changes across the resume
seam, and time is the only clock every writer agreed on.

All identifiers PascalCase (project convention).
"""

import re
import numpy as np

_LatticeRe = re.compile(r'Lattice="([^"]+)"')
_TimeRe = re.compile(r"Time=([-+\d.eE]+)")
_StepRe = re.compile(r"Step=(\d+)")


def ParseComment(CommentLine):
    """Return (Lattice 3x3, TimeFs, Step) from either comment-line style."""
    LatticeMatch = _LatticeRe.search(CommentLine)
    if LatticeMatch is None:
        raise ValueError(f"No Lattice= field in comment line: {CommentLine[:80]!r}")
    Lattice = np.array(LatticeMatch.group(1).split(), dtype=float).reshape(3, 3)
    TimeMatch = _TimeRe.search(CommentLine)
    TimeFs = float(TimeMatch.group(1)) if TimeMatch else np.nan
    StepMatch = _StepRe.search(CommentLine)
    Step = int(StepMatch.group(1)) if StepMatch else -1
    return Lattice, TimeFs, Step


def _PeekTime(CommentLine):
    Match = _TimeRe.search(CommentLine)
    return float(Match.group(1)) if Match else np.nan


def IterateFrames(Path, TimeStrideFs=None, StartTimeFs=0.0, EndTimeFs=None,
                  MaxFrames=None, Stride=1):
    """Yield frames one at a time.

    Parameters
    ----------
    Path : str
        Trajectory file.
    TimeStrideFs : float or None
        Yield the first frame at or after every multiple of TimeStrideFs (grid
        aligned, starting at StartTimeFs). Frames whose time the grid has already
        passed are skipped, which also drops overlapping frames across a resume
        seam. None = no time selection.
    StartTimeFs, EndTimeFs : float
        Time window, inclusive. EndTimeFs None = whole file.
    MaxFrames : int or None
        Stop after this many yielded frames.
    Stride : int
        Frame-index stride, only used when TimeStrideFs is None.

    Yields
    ------
    dict with FrameIndex, TimeFs, Step, Lattice (3x3), Symbols (N,) str,
    Positions (N,3) float Cartesian Angstrom as written (not wrapped).
    """
    if TimeStrideFs is not None and TimeStrideFs <= 0:
        raise ValueError("TimeStrideFs must be positive")
    NextTarget = StartTimeFs
    Yielded = 0
    FrameIndex = -1
    with open(Path, "r") as Handle:
        while True:
            CountLine = Handle.readline()
            if CountLine == "":
                return
            CountLine = CountLine.strip()
            if not CountLine:
                continue
            AtomCount = int(CountLine)
            CommentLine = Handle.readline()
            FrameIndex += 1

            if TimeStrideFs is not None:
                TimeFs = _PeekTime(CommentLine)
                if EndTimeFs is not None and TimeFs > EndTimeFs:
                    return
                Keep = TimeFs >= NextTarget
            else:
                Keep = FrameIndex % Stride == 0

            if not Keep:
                for _ in range(AtomCount):
                    Handle.readline()
                continue

            Lattice, TimeFs, Step = ParseComment(CommentLine)
            if TimeFs < StartTimeFs or (EndTimeFs is not None and TimeFs > EndTimeFs):
                for _ in range(AtomCount):
                    Handle.readline()
                continue
            Symbols = np.empty(AtomCount, dtype="<U2")
            Positions = np.empty((AtomCount, 3), dtype=float)
            for Row in range(AtomCount):
                Fields = Handle.readline().split()
                Symbols[Row] = Fields[0]
                Positions[Row, 0] = Fields[1]
                Positions[Row, 1] = Fields[2]
                Positions[Row, 2] = Fields[3]

            yield {
                "FrameIndex": FrameIndex,
                "TimeFs": TimeFs,
                "Step": Step,
                "Lattice": Lattice,
                "Symbols": Symbols,
                "Positions": Positions,
            }

            if TimeStrideFs is not None:
                # Advance the grid past this frame (handles gaps wider than one stride).
                while NextTarget <= TimeFs:
                    NextTarget += TimeStrideFs
            Yielded += 1
            if MaxFrames is not None and Yielded >= MaxFrames:
                return


def ScanTimes(Path):
    """Return (TimeFs array, AtomCount array) for every frame, reading comment lines only."""
    Times, Counts = [], []
    with open(Path, "r") as Handle:
        while True:
            CountLine = Handle.readline()
            if CountLine == "":
                break
            CountLine = CountLine.strip()
            if not CountLine:
                continue
            AtomCount = int(CountLine)
            Times.append(_PeekTime(Handle.readline()))
            Counts.append(AtomCount)
            for _ in range(AtomCount):
                Handle.readline()
    return np.array(Times), np.array(Counts)
