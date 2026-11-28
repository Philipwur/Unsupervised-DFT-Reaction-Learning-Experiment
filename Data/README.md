# Data

Trajectories are not stored in this repository (about 1 GB each).

Expected layout:

```
Data/datasets/ZrC/873_1.xyz ... 1273_4.xyz            16 trajectories
Data/datasets/ZrC/RateAnalysis_873_1.csv ...          gas-removal ledger per trajectory
```

File names are `<temperature in K>_<cell index 1 to 4>`. To keep the data elsewhere, set the
environment variable `RD_DATA_DIR` to the folder that contains `ZrC/`.

Format: xyz with one comment line per frame carrying the lattice, the MD step and the time in fs.
The atom count changes along a run because O2 is injected and CO and CO2 are removed, so every
frame carries its own atom count. Two comment-line styles occur within one file (plain and
extended xyz, at a restart seam). `Pipeline/Lib/TrajectoryIO.py` reads both.

The simulations are described in arXiv:2610.03293, and their input files are at
https://github.com/Philipwur/ZrC-Oxidation-Paper-Inputs.
