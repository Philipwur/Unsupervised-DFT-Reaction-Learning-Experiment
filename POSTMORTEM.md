# Post-mortem

These are my notes on why the unsupervised pipeline did not give me anything beyond the bond rules. They cover the ZrC part only. Sections 1 to 3 are measurements. Section 4 is my own explanation, which I have not tested separately.

## 1. Outcome

The pipeline reproduced the Paper 1 carbon counts to within 5 atoms out of 183 without being told what a chain carbon or a gas carbon is, so as a classifier it works.

It did not find any state or reaction that the bond rules do not already describe. I had fixed three tests in advance to decide this, and all three were negative.

In the cases where the learned states and the bond rules disagreed, I looked at the atoms, and the bond rules were right each time. I had written down a few mechanistic claims early on that came from the learned states, and I withdrew them after these checks.

I now use the bond rules as the classifier again and keep the learned states as an independent check on them. Several parts of the code are still in use: the trajectory reader, the per-frame atom table, the 0.2 ps persistence rule, the comparison with Paper 1 and the bootstrap over whole trajectories.

## 2. Measurements

The mixture found the known states: bulk, sub-surface and surface carbon, carbon with one or two oxygens, chain anchors, chain interiors, carbonyl ends, and gas-phase and adsorbed O₂. The carbon states agreed with the rule labels to 0.98 on average.

A second version uses no labels at any step. It merges mixture components according to how quickly atoms move back and forth between them. It gave 36 / 34 / 49 / 70 chain carbons at the four temperatures, against 35 / 31 / 48 / 69 in Paper 1.

HDBSCAN left 27 to 66% of carbon environments and 42 to 53% of zirconium environments unassigned, for every setting I tried.

At the finest state level, 60% of all transitions were thermal back-and-forth, and 20 to 40% reversed within 1 ps. Coarsening to chemical families reduced the transitions in one trajectory from 1018 to 374.

Of 27 event classes, 12 keep their count within 20% across settings and 11 change by 40% or more. The zirconium states were never usable. The barrier of the main zirconium transition came out between 0.07 and 0.19 eV depending on which dictionary was used.

For predicting whether an oxygen-loaded lattice carbon gains a second oxygen within 5 ps (validation grouped by atom), bond counts gave an AUC of 0.532, bond counts and depth 0.562, and bond counts, depth and learned state 0.530.

The learned states can flag a structure that was not in the training data, which the rules cannot do. An ideal cubic oxycarbide cell that I gave it as a test ended up in the lowest 0.3% of the density.

## 3. Choices that were made by hand

The method needed more manual decisions than I expected before the output could be read as chemistry.

| Choice | Value |
|---|---|
| Time a change must last before it counts | 0.2 ps (this has the largest effect on the counts) |
| Filter against flicker | a bond count must change by at least 0.5 |
| State level | chemically named families, which rely on the bond rule |
| Splitting of mixed states | threshold 0.7 on two bond counts |
| Merging in the label-free version | reversal score 0.3 (almost nothing merges at 0.4, the Paper 1 comparison fails at 0.2) |
| Linking of changes into events | within 0.3 ps and 3.5 Å |
| Number of states | 95% of the held-out likelihood gain |
| Descriptor | cutoff and width were varied, n_max and l_max were not |

## 4. Why I think it did not work

### Bond changes are discrete, SOAP is continuous

A reaction in these cells is an atom gaining or losing a neighbour, and a bond count records exactly that. A SOAP vector contains the same change together with everything else about the neighbourhood. At 900 to 1300 K most of that extra content is thermal motion and how deep the atom sits below the surface. The 0.98 agreement suggests that the learned states are mostly the rule labels with further subdivisions, and the prediction test indicates that the subdivisions carry no information about what the atom does next.

### No density peaks at a growing interface

Density-based clustering assumes states that the system returns to many times. At an interface that is being driven, each atom goes through its intermediate environments once, on its way from carbide to oxide or to gas. Those environments are short-lived and there are few of them at any time, so they have low density almost by definition. HDBSCAN labelling them as noise is the expected behaviour for this kind of data. The mixture avoids the problem by covering the whole cloud, but then the boundaries between components are arbitrary and atoms near a boundary cross it by vibrating. I think this explains both the flicker and the fact that only lattice, chain and gas, which are separated by a real gap, were stable.

### Many states and few events

With about 20 states per element there are several hundred possible transitions, and most of them have fewer than 12 events. Ten events already means a counting error of about 30%. Zero observed events is still compatible with three at the 95% level. For this amount of data, a small number of states defined beforehand is the more reliable option.

### Less independent data than it seems

The clustering used a few hundred thousand environments. For any statement about temperature, though, the independent unit is the trajectory, and there are four per temperature. The atoms within one cell share the gas supply, the surface and the history.

### The names come from the rules

A learned state has to be named before anyone can read the results, and I named each one after its most common rule label. Any statement in chemical terms therefore depended on the rules anyway.

### Limits of the prediction test

All feature sets scored close to chance, including bond counts alone. In an open cell that is fed from the gas, whether a carbon receives its next oxygen within 5 ps probably depends on an O₂ molecule arriving from beyond the 5 Å cutoff, which a descriptor of the carbon's surroundings cannot contain. The test tells me the learned state adds no information. It does not tell me whether the process could be predicted with other features.

## 5. Where it could still be useful

- Checking new runs for environments that the dictionary has not seen.
- Larger data sets. Trajectories from a machine-learned potential in bigger cells would give enough events per class.
- Averaging the descriptor over a few tenths of a ps before clustering, to remove thermal spread first. I did not try this.
- Detecting changes in the bond graph first and clustering those changes by their surroundings, instead of clustering states.

## 6. What I would do the same way again

- Compare against a known result before looking for new ones.
- Look at the atoms for every result that will be quoted.
- Write down the deciding tests before running them. It made the decision to stop clear.
- Bootstrap over trajectories instead of atoms. For one barrier this widened the uncertainty from 0.02 to 0.05 eV.
- Read a count of zero in a finely divided state space as "fewer than about three".
- Count the independent units before planning the analysis.
