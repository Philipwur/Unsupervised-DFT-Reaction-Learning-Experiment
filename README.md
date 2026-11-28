# Unsupervised reaction discovery in AIMD of ZrC oxidation

This is a side project from my PhD. In my first paper ([arXiv:2610.03293](https://arxiv.org/abs/2610.03293), called Paper 1 below) I classified carbon atoms in oxidising ZrC with hand-written bond rules: lattice carbon, carbon in a chain, carbon that left as CO or CO₂. Here I tried to get the same kind of states out of the trajectories by clustering atomic environments, with no rules given. I was hoping it would also pick up reactions I had not written a rule for.

It reproduced the states I already had. It did not find new ones, and the event counts it gave depended on the clustering settings. After about a week I went back to the bond rules. I'm keeping the code here with the checks I ran, and [POSTMORTEM.md](POSTMORTEM.md) has my notes on why I think it did not work.

The trajectories were generated with [SGUSCHI](https://github.com/Philipwur/SGUSCHI).

## Results in brief

- The learned states give the Paper 1 chain-carbon counts to within 5 atoms out of 183, with no labels used anywhere.
- This holds for the nine descriptor, PCA and seed settings I tried (0 to 8 atoms difference).
- HDBSCAN leaves 27 to 66% of the carbon environments unassigned. A Gaussian mixture assigns all of them but needs 16 to 20 states per element.
- Of 27 event classes, 12 keep their count within 20% across settings and 11 change by 40% or more.
- Adding the learned state to bond counts does not improve the prediction of what a carbon atom does next (AUC 0.530 against 0.562).

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 | `Stage1_Soap.py` | SOAP descriptor for every atom, one frame per ps (DScribe, cutoff 5.0 Å, n_max 6, l_max 4, width 0.5 Å, 1500 features) |
| 2 | `Stage2_Pca.py` | PCA per element, fitted once and then kept fixed (95% of variance, 10 to 20 components) |
| 3 | `Stage3_Cluster.py` | Gaussian mixture per element, number of states chosen on held-out likelihood. HDBSCAN can be selected for comparison |
| 4 | `Stage4_Classify.py` | Assigns a state to every atom in every 50 fs frame and tracks atom identities through O₂ injection and CO/CO₂ removal |
| 5 | `Stage5_Events.py` | Confirms a state change once it has lasted 0.2 ps and links changes that are close in time and space into one event |
| 6 | `Stage6_Kinetics.py` | Rates per event class with censoring and exact intervals, Arrhenius fits |
| 7 | `Stage7_Pathways.py` | Sequence of states per atom and the outcome at the end of the run |
| 8 | `Stage8_Mechanism.py` | Writes each event as a balanced equation |

`Pipeline/` also has `CheckGate_ZrC.py` (the comparison with Paper 1), `ViewEvent.py` (prints one event atom by atom) and the two sensitivity sweeps, `SweepDescriptor.py` and `SweepReduction.py`.

The input is 16 trajectories, four temperatures between 873 and 1273 K with four independent cells each, about 140 ps and 1 GB per trajectory. That is 281 433 atomic environments. A full run takes about an hour on a 12-core desktop without a GPU.

## Comparison with Paper 1

Before reading anything new from the output, I checked that the pipeline finds the carbon states of Paper 1 without being given them, and that it gets the counts right.

<img src="Figures/Fig1_Gate.png" width="720">

*Figure 1. (a) Chain carbons after 140 ps, summed over the four cells at each temperature. Line: bond rules, as published. Circles: learned states under nine settings, spread sideways so that they do not overlap. (b) Difference from the published count for each setting, in atoms, summed over the four temperatures (183 chain carbons in total). The four SOAP settings are above the grey line, the PCA and seed variants below it.*

Carbon leaving as gas matched the removal ledger of the simulations in every variant. The barrier for chain formation was between 0.24 and 0.30 eV in all nine.

I also looked at a few events of every class atom by atom with `ViewEvent.py`. That is how I found a minimum-image bug that counted a CO₂ as CO, and one carbon state that had been given the wrong name. Both were invisible in the summary numbers.

## Why the event counts cannot be trusted

I started with HDBSCAN and dropped it on the first day, because it treats low-density environments as noise and at a reacting interface that is most of the atoms I care about (Figure 2c). The Gaussian mixture assigns every atom, but the states it finds for oxygen-loaded carbon are not separate groups in descriptor space. In Figure 2a lattice and chain carbon are apart. In Figure 2b, carbon with one or two oxygen neighbours is spread over both of them.

<img src="Figures/Fig2_Continuum.png" width="720">

*Figure 2. (a) Carbon environments on the first two principal components, marked by bond-rule label. (b) The same points marked by the number of oxygen neighbours. The points are 12 000 of the 94 037 carbon environments, drawn at random over all temperatures, and the labels were added after the fit. (c) Share of environments that HDBSCAN leaves unassigned, one circle per setting, spread sideways. (d) Gain in held-out log-likelihood of the mixture against the number of states. The grey line is 95% of the gain and the dots mark the number chosen, given in brackets.*

Since the mixture is dividing up a continuous cloud, the boundaries between states move when the settings change, and an atom close to a boundary crosses it through thermal motion alone. At the finest level 60% of all transitions were of that kind. The event counts move with the boundaries (Figure 3). The stable classes at the top are the ones with a clear bond change, which the bond rules detect as well. The unstable ones are mainly the two-oxygen states and the transitions between gas-phase and adsorbed O₂.

<img src="Figures/Fig3_ClassStability.png" width="720">

*Figure 3. Coefficient of variation of the event count of each class, across the four descriptor settings (filled) and across the PCA and seed variants (open). A class with one symbol appears in only one of the two sweeps. The shaded region starts at 40%. Right axis: typical number of events of the class in 16 cells over 140 ps.*

Merging the mixture states into chemically named families makes the output readable, but the names come from the bond rules, so that version is no longer unsupervised.

## Prediction test

I decided on three tests before running them, to settle whether the learned states were worth keeping. The main one takes a lattice carbon that has one oxygen attached and predicts whether it gains a second within 5 ps, using logistic regression with cross-validation grouped by atom.

<img src="Figures/Fig4_KillTest.png" width="520">

*Figure 4. AUC for three sets of features. The bars start at 0.5, which is chance. The coloured bar includes the learned state.*

The learned state does not help. The other two tests were negative as well. They asked whether sub-states of one family differ in what happens to them, and whether the rarest 0.1% of environments contain anything unknown. The scripts are in `KillTests/`.

All three feature sets are close to chance, including plain bond counts. I think this is because the next oxygen has to arrive from the gas, from further away than the 5 Å that the descriptor covers. So I read the result as "the learned state adds no information", and I would not conclude from it that the process cannot be predicted at all.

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

The scripts default to the `ZrC` dataset and write to `Cache/`. A stage skips anything it has already computed. Inputs, outputs and options are in each script's docstring and under `--help`.

The trajectories are not in the repository because of their size. They go in `Data/datasets/ZrC/`, or set `RD_DATA_DIR` to where they are (see [Data/README.md](Data/README.md)).

The figures can be redrawn without the trajectories. Each has its own script in `Figures/` (for example `python Figures/Fig1_Gate.py`), reading the small files in `Figures/Data/`.

## Notes

- This is a tidied copy of research code from August and September 2026, and the numbers are from the project log of that time. I have syntax-checked the pipeline after tidying but not rerun it from the start. The figure scripts have been run.
- The AUC values in Figure 4 are copied from the log of the original run.
- The "Reference" row in Figure 1b used PCA coordinates fitted on a larger data set with two more compositions, which are not in this repository. The four SOAP rows use ZrC only and are what this repository reproduces.
- The code also handles cells that contain nitrogen, which is why the descriptor has an N channel that stays empty for ZrC.
- Identifiers are in PascalCase, as in the rest of my project code.

## Layout

```
Pipeline/      the eight stages, helper scripts and Lib/ (configuration, trajectory reader, plotting)
KillTests/     the three tests described above
Graveyard/     the HDBSCAN sweep with its results
Notes/         descriptor sensitivity tables and the cluster atlas for ZrC
Figures/       figure scripts, their data and the figures
Data/          place for the trajectories
```

## Licence

This work is licensed under the MIT licence, see [LICENSE](LICENSE). The copyright waiver of TU Delft is in [COPYRIGHT_WAIVER.md](COPYRIGHT_WAIVER.md).
