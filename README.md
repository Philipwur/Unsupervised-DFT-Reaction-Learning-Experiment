# Unsupervised reaction discovery in AIMD of ZrC oxidation

I had 16 *ab initio* MD trajectories of zirconium carbide oxidising, and a set of hand-written bond rules for deciding which carbon atom is in the lattice, in a carbon chain, or gone as CO. The idea here was to drop the rules and let the data say what the states are: fingerprint every atom, cluster the fingerprints, and read reactions off the transitions between clusters. Maybe it would find chemistry I hadn't thought to write a rule for.

It found everything I already knew and nothing I didn't. This repo has the pipeline, the tests that made me stop, and my notes on why it went that way ([POSTMORTEM.md](POSTMORTEM.md)).

The trajectories come from the small-cell DFT oxidation runs in my first paper ([arXiv:2610.03293](https://arxiv.org/abs/2610.03293), "Paper 1" below), made with [SGUSCHI](https://github.com/Philipwur/SGUSCHI).

## The short version

- With no labels at all, the learned states give the same chain-carbon counts as Paper 1, to within 5 atoms out of 183.
- That holds across nine different descriptor, PCA and seed settings.
- The atomic environments at the interface are a smooth cloud, so the clustering ends up cutting it into arbitrary tiles.
- Because of that, 11 of 27 event classes change their count by 40 % or more depending on settings.
- Knowing an atom's learned state doesn't help predict what it does next. Counting its bonds does just as well.

So I went back to bond rules, and kept the learned states as a sanity check on them.

## What the pipeline does

| Stage | Script | In plain words |
|---|---|---|
| 1 | `Stage1_Soap.py` | SOAP fingerprint for every atom, one frame per ps (DScribe; cutoff 5.0 Å, n_max 6, l_max 4, width 0.5 Å, 1500 features) |
| 2 | `Stage2_Pca.py` | PCA per element, fitted once and frozen (95 % of variance, 10 to 20 components) |
| 3 | `Stage3_Cluster.py` | Gaussian mixture per element. The number of states is picked on held-out likelihood. HDBSCAN is still in there if you want to see it fail |
| 4 | `Stage4_Classify.py` | Every atom in every 50 fs frame gets a state. Atom identities are tracked through O₂ injection and CO/CO₂ removal |
| 5 | `Stage5_Events.py` | A state change counts once it has lasted 0.2 ps. Changes close in time and space are linked into one multi-atom event |
| 6 | `Stage6_Kinetics.py` | Rates per event class with censoring and exact intervals, then Arrhenius fits |
| 7 | `Stage7_Pathways.py` | The sequence of states each atom goes through, and where it ends up |
| 8 | `Stage8_Mechanism.py` | Events written out as balanced equations |

There are also helpers in `Pipeline/` for the validation gate (`CheckGate_ZrC.py`), for looking at one event atom by atom (`ViewEvent.py`) and for the sensitivity sweeps (`SweepDescriptor.py`, `SweepReduction.py`).

The input is 16 trajectories: four temperatures between 873 and 1273 K, four independent cells each, about 140 ps and 1 GB apiece. That gives 281 433 atomic environments to learn from. The whole thing runs in about an hour on a 12-core desktop, no GPU needed.

## What worked

Before reading any new chemistry off the output, I set a gate: the pipeline had to find the carbon states I already knew, by itself, and get the Paper 1 counts right. It did.

![The learned states recover the published chain-carbon counts under nine settings](Figures/Fig1_Gate.png)

The same goes for the carbon leaving as gas, which matched the removal ledger of the simulations in every variant. The chain-formation barrier also barely moved (0.24 to 0.30 eV across the nine variants).

The other thing that worked was looking at atoms. I viewed a handful of events per class, and that caught a minimum-image bug that was reading a CO₂ as CO, plus a carbon state with the wrong name. Neither showed up in any summary statistic.

## What didn't

The first clustering method I tried was HDBSCAN, and it lasted a day. It looks for dense blobs and calls everything else noise, and at a reacting interface most of the interesting atoms are "everything else". The Gaussian mixture that replaced it assigns every atom to something, but look at panels a and b below. Lattice carbon and chain carbon do sit apart. Carbon with one or two oxygens attached, which is exactly what I wanted to resolve, is smeared over both.

![Carbon environments in PCA space, HDBSCAN noise fractions and mixture size](Figures/Fig2_Continuum.png)

When you tile a smooth cloud, where the tile borders fall depends on the settings, and atoms near a border hop across it just by vibrating. At the finest level 60 % of all "transitions" were this kind of flicker. It also means the event counts aren't stable. The ones at the top of the next figure are the events with a clean bond change, which bond rules catch anyway. The ones at the bottom are mostly two-oxygen states and O₂ adsorption bookkeeping.

![Spread of each event count across settings](Figures/Fig3_ClassStability.png)

I could make the output readable by merging tiles into chemically named families, but the names come from the bond rules. At that point it isn't unsupervised any more.

## The test that ended it

Before running them, I wrote down three tests that the learned states had to pass to earn their keep. The main one: take a lattice carbon that has picked up one oxygen, and predict whether it picks up a second within 5 ps. Does knowing the learned state help? Cross-validation was grouped by atom, so no atom is in both training and test.

![AUC for three feature sets](Figures/Fig4_KillTest.png)

It doesn't. The other two tests (do sub-states of the same family behave differently, and is there anything unknown hiding in the rarest 0.1 % of environments) came out negative too. The scripts are in `KillTests/`.

One caveat I'd add: every feature set is close to chance here, including plain bond counts. My guess is that whether a carbon gets its next oxygen depends mostly on an O₂ arriving from outside the 5 Å the descriptor can see. So the test says the learned state adds nothing. It doesn't say the process is unpredictable.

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

Everything defaults to the `ZrC` dataset and writes to `Cache/`. Stages skip work that's already done. Each script has its inputs, outputs and options in the docstring (`--help`).

The trajectories are too big for the repo. Put them in `Data/datasets/ZrC/` or point `RD_DATA_DIR` at them. Details are in [Data/README.md](Data/README.md).

To redraw the figures you don't need any of that: `python Figures/MakeFigures.py` works from the small files in `Figures/Data/`.

## Things you should know

- This is a tidied copy of research code from August and September 2026. The numbers come from the project log of that time. After tidying I syntax-checked the pipeline but have not rerun it from scratch. The figure script I did run.
- The AUC values in the last figure are typed in from the log of the original run.
- The "reference settings" row in the first figure used PCA coordinates fitted on a bigger data set that included two more compositions, which aren't in this repo. The four SOAP rows use ZrC only, and that is what this repo reproduces.
- The code can handle nitrogen-containing cells (that's why the descriptor has an empty N channel). Only ZrC is included here.
- Identifiers are in PascalCase. Project habit.

## What's where

```
Pipeline/      the eight stages, helpers, and Lib/ (config, trajectory reader, plotting)
KillTests/     the three tests that decided it
Graveyard/     the HDBSCAN sweep and why I dropped it
Notes/         descriptor sensitivity tables and the cluster atlas for ZrC
Figures/       the four figures, the script that draws them, and its data
Data/          where the trajectories go
```

Philip Würzner, TU Delft
