"""Sensitivity of the event layer to its four knobs, on one dictionary and dataset.

Runs Stage 5 once per setting into <level>__<suffix>, then the ZrC gate (when the
dataset is ZrC), and collects for every setting the gate counts and the event counts
of the reference setting's top signatures. Knobs: persistence (ps), linking window
(ps), linking distance (A), kinetic lumping threshold (kinetic level only).

Usage (from Pipeline/):
    python SensitivityEvents.py --tag Pooled --dataset ZrC --level family
    python SensitivityEvents.py --tag Pooled --dataset ZrC --level kinetic --top 20

Output: Cache/Stage5_Events/<tag>/<dataset>/Sensitivity_<level>.csv and a printed table.
Each variant's full Stage-5 output stays in its own folder for inspection.
"""

import os
import sys
import argparse
import subprocess

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402

Settings = [
    ("ref",      {}),
    ("p0.1",     {"--persistence-ps": "0.1"}),
    ("p0.4",     {"--persistence-ps": "0.4"}),
    ("w0.2",     {"--time-window-ps": "0.2"}),
    ("w0.5",     {"--time-window-ps": "0.5"}),
    ("d3.0",     {"--space-cutoff": "3.0"}),
    ("d4.0",     {"--space-cutoff": "4.0"}),
]
KineticSettings = [
    ("lump0.25", {"--lump-threshold": "0.25"}),
    ("lump0.35", {"--lump-threshold": "0.35"}),
]


def Run(Args):
    Result = subprocess.run([sys.executable] + Args, cwd=Config.PipelineDir, capture_output=True, text=True)
    if Result.returncode != 0:
        print(Result.stdout[-2000:], Result.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(Args)}")
    return Result.stdout


def Main():
    Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Parser.add_argument("--tag", default="Pooled")
    Parser.add_argument("--dataset", default="ZrC")
    Parser.add_argument("--level", default="family")
    Parser.add_argument("--top", type=int, default=20)
    Parser.add_argument("--horizon-ps", type=float, default=140.0)
    Args = Parser.parse_args()

    Variants = Settings + (KineticSettings if Args.level == "kinetic" else [])
    Base = os.path.join(Config.CacheDir, "Stage5_Events", Args.tag, Args.dataset)
    Rows = []
    RefSig = None
    for Suffix, Extra in Variants:
        Call = ["Stage5_Events.py", "--tag", Args.tag, "--dataset", Args.dataset, "--level", Args.level,
                "--out-suffix", Suffix]
        for K, V in Extra.items():
            Call += [K, V]
        print(f">>> {Suffix}: {Extra}", flush=True)
        Run(Call)
        Dir = os.path.join(Base, f"{Args.level}__{Suffix}")
        Ev = pd.read_parquet(os.path.join(Dir, "Events.parquet"))
        Ev = Ev[Ev.OnsetPs <= Args.horizon_ps]
        Sig = Ev.groupby("Signature").size().sort_values(ascending=False)
        if RefSig is None:
            RefSig = Sig.head(Args.top)
        Row = {"Setting": Suffix, "Transitions": int(pd.read_parquet(os.path.join(Dir, "Transitions.parquet")).shape[0]),
               "Events": int(len(Ev)), "Signatures": int(Sig.size)}
        if Args.dataset == "ZrC":
            Out = Run(["CheckGate_ZrC.py", "--tag", Args.tag, "--level", f"{Args.level}__{Suffix}"])
            Gate = pd.read_csv(os.path.join(Dir, "ValidationGate.csv"))
            Row["Chain873_973_1073_1273"] = "/".join(str(int(V)) for V in Gate.MacroChain)
        for Name, N in RefSig.items():
            Row[Name[:60]] = int(Sig.get(Name, 0))
        Rows.append(Row)
    Table = pd.DataFrame(Rows).set_index("Setting")
    Path = os.path.join(Base, f"Sensitivity_{Args.level}.csv")
    Table.to_csv(Path)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(Table.T.to_string())
    print(f"wrote {Path}")


if __name__ == "__main__":
    Main()
