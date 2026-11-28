# Unsupervised reaction discovery in AIMD of ZrC oxidation

An eight-stage machine-learning pipeline that tries to find reaction states and reaction events in *ab initio* molecular dynamics trajectories without being told what to look for, and an honest account of why it did not beat simple bond counting.

**Result in one paragraph.** With no labels, the pipeline recovered the known carbon states of oxidising ZrC and reproduced the published carbon counts to within 5 atoms out of 183. It did not discover anything new. Three tests that were fixed before they were run all came out negative: the learned states contained no state outside the bond-rule vocabulary, no extra information about an atom's fate, and no predictive power beyond bond counts. The work therefore went back to physical bond rules, and the learned layer was kept only as an independent check. [POSTMORTEM.md](POSTMORTEM.md) explains why.

The trajectories come from the small-cell DFT oxidation simulations described in
P. Würzner *et al.*, "Illuminating early ZrC oxidation using ensemble small-cell DFT with dynamic gas management", [arXiv:2610.03293](https://arxiv.org/abs/2610.03293) ("Paper 1" below), generated with [SGUSCHI](https://github.com/Philipwur/SGUSCHI).

## The pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 | `Stage1_Soap.py` | SOAP descriptor for every atom of every learning frame (DScribe; cutoff 5.0 Å, n_max 6, l_max 4, width 0.5 Å, 1500 features; one frame per ps) |
| 2 | `Stage2_Pca.py` | One PCA per element, fitted once and then frozen (95 % of variance, about 10 to 20 components) |
| 3 | `Stage3_Cluster.py` | Full-covariance Gaussian mixture per element. The number of states is the smallest that reaches 95 % of the held-out log-likelihood gain. HDBSCAN is available for comparison |
| 4 | `Stage4_Classify.py` | Every atom in every 50 fs frame is classified against the frozen dictionary, with persistent atom identities across gas injection and removal |
| 5 | `Stage5_Events.py` | A state change is confirmed after 0.2 ps. Confirmed changes close in time (0.3 ps) and space (3.5 Å) are linked into multi-atom events with a signature |
| 6 | `Stage6_Kinetics.py` | Rate per transition class from state episodes with censoring and exact intervals; Arrhenius fits |
| 7 | `Stage7_Pathways.py` | Ordered state sequence per atom, Markov routes from branching ratios, outcomes at the horizon |
| 8 | `Stage8_Mechanism.py` | Each event signature written as a balanced equation; routes annotated step by step |

Supporting scripts in `Pipeline/`: `CheckGate_ZrC.py` (the validation gate), `ViewEvent.py` (look at one event atom by atom), `SweepDescriptor.py` and `SweepReduction.py` (sensitivity), `SensitivityEvents.py`, `PlotPopulations.py`, `MakeAtlas.py`, `CompareDictionaries.py`, `CompareRates.py`, `CompareSignatures.py`, `RunPostClassify.py`.

Input is 16 trajectories (four temperatures from 873 to 1273 K, four independent cells each, about 140 ps and 1 GB per trajectory). The learning set is 281 433 atomic environments. The whole chain takes about an hour on a 12-core desktop without a GPU.

## What worked

**The validation gate.** Before any new chemistry was read from the output, the pipeline had to find the known carbon states by itself. Chain carbons at 140 ps, summed over the four cells per temperature:

| Source | 873 K | 973 K | 1073 K | 1273 K |
|---|---|---|---|---|
| Paper 1 (bond rules, counted independently) | 35 | 31 | 48 | 69 |
| Learned states, production register | 37 | 33 | 48 | 70 |
| Learned states, coordinates fitted on ZrC only | 36 | 34 | 48 | 71 |
| Learned states, no labels at any step | 36 | 34 | 49 | 70 |

Gas-phase carbon matched the removal ledger of the simulations in every variant.

**Robustness.** Four descriptor settings, two other PCA sizes and two random seeds left the gate and the chain-formation barrier (0.24 to 0.30 eV) essentially unchanged.

![Gate and barriers under nine variants](Figures/SweepOutcomes.png)

**Looking at atoms.** Viewing a handful of events per class exposed a minimum-image bug that read a CO₂ as CO, and a misnamed carbon state. Neither showed up in summary statistics.

## What did not work

**Density clustering found no interface states.** HDBSCAN left 27 to 66 % of carbon and 42 to 53 % of zirconium environments unassigned under every setting tried. The interface is a continuum without density peaks. The Gaussian mixture assigns everything, but only by cutting that continuum into tiles.

![HDBSCAN against the mixture, and how the number of states is chosen](Figures/ClusterChoice.png)

**The tiles are not stable.** Of 23 event classes, 12 kept their counts across descriptor and reduction variants and 5 varied by 40 % or more. Stable classes are the ones separated by a real gap (lattice, chain, gas), which are also the ones bond rules already describe.

![Event counts per class across variants](Figures/ClassStability.png)

**Fine states flicker.** At the finest level, 60 % of transitions were thermal back-and-forth across a tile border. Coarsening to chemically named families made the output readable, but the naming uses the bond rule, so the readable version is no longer label-free.

**No lift over bond counts.** The decisive test asked whether the learned state of a carbon atom helps predict what the atom does in the next 5 ps, with cross-validation grouped by atom so that no atom appears in both training and test folds:

| Features | AUC |
|---|---|
| Bond counts | 0.532 |
| Bond counts and depth below the surface | 0.562 |
| Bond counts, depth and learned state | 0.530 |

The two other tests (fate differences between sub-states, and a search for unknown structures in the lowest 0.1 % of the density) were also negative. The scripts are in `KillTests/`.

## Running it

```
conda env create -f environment.yml
conda activate reaction-discovery
cd Pipeline
python Stage1_Soap.py --jobs 6
python Stage2_Pca.py
python Stage3_Cluster.py
python Stage4_Classify.py --jobs 6
python Stage5_Events.py --drop-flicker --out-suffix nofl
python Stage6_Kinetics.py --level family__nofl
python CheckGate_ZrC.py --level family__nofl
```

Every script defaults to the dataset `ZrC` and the dictionary tag `ZrC`, and documents its inputs, outputs and options in its docstring (`--help`). Each stage writes to `Cache/` and skips work that is already there.

**Data.** Trajectories are not part of this repository. Place them as `Data/datasets/ZrC/<temperature>_<cell>.xyz` (for example `973_2.xyz`) together with the matching `RateAnalysis_<temperature>_<cell>.csv`, or point `RD_DATA_DIR` at the folder that holds `ZrC/`. See [Data/README.md](Data/README.md).

## Status and scope

- This is a cleaned copy of a research pipeline written in August and September 2026. The numbers above are quoted from the project log of that period. After cleaning, the code was syntax-checked but not rerun from start to finish.
- The production register in the gate table used PCA coordinates fitted on a larger pooled data set that included two further compositions, which are not part of this repository. The row "coordinates fitted on ZrC only" is what this repository reproduces by itself.
- The pipeline handles nitrogen-containing cells as well (hence the empty N channel in the descriptor). Only ZrC is included here.
- The three figures were drawn by the original project. The plotting script is not included.
- Identifiers are in PascalCase by project convention.

## Layout

```
Pipeline/      stage scripts, helpers and Lib/ (configuration, trajectory reader, plotting)
KillTests/     the three tests that decided the outcome
Graveyard/     HDBSCAN sweep: code, results and the reason it was dropped
Notes/         descriptor sensitivity tables and the cluster atlas for ZrC
Figures/       the three figures shown above
Data/          where the trajectories go
```

## Author

Philip Würzner, Delft University of Technology.
