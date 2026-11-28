"""Run everything after Stage 4 for one dictionary tag: Stage 5 and Stage 6 on every
dataset that has Stage-4 output, the ZrC gate, and the cross-dataset comparison.

Usage (from Pipeline/):
    python RunPostClassify.py --tag Pooled
    python RunPostClassify.py --tag Pooled --datasets ZrC,ZrCN_0.5 --level family
"""

import os
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib"))
import Config    # noqa: E402


def Run(Args):
    print("\n>>> " + " ".join(Args), flush=True)
    Result = subprocess.run([sys.executable] + Args, cwd=Config.PipelineDir)
    if Result.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(Args)}")


def Main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--tag", default="ZrC")
    Parser.add_argument("--datasets", default=",".join(Config.Datasets))
    Parser.add_argument("--levels", default="family,kinetic", help="comma list of state registers")
    Parser.add_argument("--bootstrap", type=int, default=10000)
    Parser.add_argument("--drop-flicker", action="store_true",
                        help="also run every level with bond-changing transitions only (suffix __nofl)")
    Parser.add_argument("--tag-pattern", default=None,
                        help="per-dataset dictionary tags for the cross-dataset comparisons, e.g. PerComp_{dataset}")
    Parser.add_argument("--pathways", action="store_true", help="also run Stage 7 per dataset and level")
    Parser.add_argument("--nofl-only", action="store_true",
                        help="with --drop-flicker: run only the flicker-free variant of every level")
    Args = Parser.parse_args()

    Datasets = [D for D in Args.datasets.split(",") if D]
    Levels = [L for L in Args.levels.split(",") if L]
    Variants = ([] if (Args.nofl_only and Args.drop_flicker) else [(L, False) for L in Levels]) \
        + ([(L, True) for L in Levels] if Args.drop_flicker else [])
    for Level, NoFlicker in Variants:
        OutLevel = f"{Level}__nofl" if NoFlicker else Level
        for D in Datasets:
            Tag = Args.tag_pattern.format(dataset=D) if Args.tag_pattern else Args.tag
            if not os.path.isdir(os.path.join(Config.CacheDir, "Stage4_Classify", Tag, D)):
                print(f"no Stage-4 output for {D} under {Tag}, skipped")
                continue
            Call = ["Stage5_Events.py", "--tag", Tag, "--dataset", D, "--level", Level]
            if NoFlicker:
                Call += ["--drop-flicker", "--out-suffix", "nofl"]
            Run(Call)
            if D == "ZrC":
                Run(["CheckGate_ZrC.py", "--tag", Tag, "--level", OutLevel])
            Run(["Stage6_Kinetics.py", "--tag", Tag, "--dataset", D, "--level", OutLevel,
                 "--bootstrap", str(Args.bootstrap)])
            if Args.pathways:
                Run(["Stage7_Pathways.py", "--tag", Tag, "--dataset", D, "--level", OutLevel])
        if len(Datasets) < 2:
            print("one dataset only: cross-dataset comparisons skipped")
            continue
        TagArgs = ["--tag-pattern", Args.tag_pattern] if Args.tag_pattern else ["--tag", Args.tag]
        Run(["CompareSignatures.py", "--level", OutLevel] + TagArgs)
        Run(["CompareRates.py", "--level", OutLevel, "--bootstrap", str(min(Args.bootstrap, 5000))] + TagArgs)


if __name__ == "__main__":
    Main()
