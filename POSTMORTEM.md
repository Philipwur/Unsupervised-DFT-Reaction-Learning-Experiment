# Post-mortem

This covers the ZrC part of the project. Sections 1 to 3 report what was measured. Section 4 is an interpretation of why it went this way and was not tested separately.

## 1. Verdict

- The pipeline worked as an instrument. Without being told what a chain carbon or a gas carbon is, it reproduced the published carbon counts of ZrC to within 5 atoms out of 183.
- It did not discover anything. Three tests fixed in advance were all negative.
- Where the learned states disagreed with the bond rules, the bond rules were right in every case that was checked by looking at atoms. Several early mechanistic claims that came from the learned states were withdrawn after such checks.
- The work switched to bond rules as the primary classifier. The learned layer remains as an independent check.
- What survives is infrastructure and habits: the trajectory reader, the per-frame atom table, the 0.2 ps persistence rule, the validation gate, the bootstrap over whole trajectories, and viewing events before believing them.

## 2. What was measured

**It found the known states unprompted.** Bulk, sub-surface and surface carbon, carbon with one or two oxygens, chain anchors, chain interiors, carbonyl ends, gas and adsorbed O₂. The carbon states agreed with the rule labels to 0.98 on average.

**A version with no labels at all.** A second register merged mixture components only by how fast their mutual transitions reverse. It passed the same gate (36 / 34 / 49 / 70 chain carbons against 35 / 31 / 48 / 69).

**Density clustering failed on the first day.** HDBSCAN left 27 to 66 % of carbon and 42 to 53 % of zirconium environments unassigned under every setting.

**Fine states flicker.** 60 % of all transitions at the fine level were thermal changes back and forth, with 20 to 40 % reversing within 1 ps. Coarsening to family states cut the transitions in one trajectory from 1018 to 374.

**Half the event classes were unstable.** Of 23 classes, 12 agreed across variants and 5 varied by 40 % or more. The split of CO release between two routes changed from variant to variant. The zirconium side never became usable: its barrier came out between 0.07 and 0.19 eV depending on the dictionary.

**No lift over counts.** Predicting whether an oxygen-loaded lattice carbon gains a second oxygen within 5 ps, with validation grouped by atom: bond counts alone gave an AUC of 0.532, counts and depth 0.562, and adding the learned state 0.530.

**It can flag structures it has not seen.** An ideal cubic oxycarbide test cell was classified with full confidence but landed in the lowest 0.3 % of the density. This is the one capability the rules do not have.

## 3. How unsupervised it was

A person had to make these choices before the output read as chemistry.

| Choice | Value |
|---|---|
| Persistence before a change counts | 0.2 ps, the setting that matters most for counts |
| Guard against flicker | a bond count must change by 0.5 |
| Level of states | chemically named families, which use the bond rule |
| Splitting of mixed states | threshold 0.7 on two bond counts |
| Merging in the label-free register | reversal score 0.3 (0.4 merges almost nothing, 0.2 breaks the gate) |
| Linking of events | 0.3 ps and 3.5 Å |
| Number of states | 95 % of the held-out likelihood gain |
| Descriptor | cutoff and width were varied, n_max and l_max were not |

## 4. Why (interpretation)

**The chemistry is discrete and the descriptor is continuous.** A reaction in these cells is a change of bond topology: an atom gains or loses one neighbour. A bond count records that exactly. A SOAP vector records the same change plus everything else about the neighbourhood, and at 900 to 1300 K most of the rest is thermal motion and distance from the surface. The 0.98 agreement says the learned states are close to a refinement of the rule labels. A refinement can add information only inside a rule class, and the prediction test says that part carries none.

**Clustering looks for density peaks, and a growing interface has none.** Density clustering assumes stable states that a system visits again and again. At a driven interface each atom passes through a sequence of environments once, and those environments are spread continuously between carbide and oxide. Transition environments are short-lived and few, so they are low density by construction. HDBSCAN calling them noise was the method working as designed on data that do not fit its premise. A mixture covers the continuum with tiles instead, and an atom near a tile border crosses it by vibrating. That is the flicker, and it is why only states separated by a real gap were stable.

**A fine state space and few events make false zeros.** With about 20 states per element there are several hundred possible transitions, and most classes hold fewer than 12 events. For a class with 10 events the counting error alone is about 30 %. For a class with zero observed events the 95 % upper limit is still 3. Coarse states defined in advance are the statistically safer choice at this amount of data.

**The amount of data was smaller than it looked.** The clustering saw hundreds of thousands of atomic environments, but for any claim about temperature the independent unit is the trajectory, and there are four per temperature. Atoms in one cell share their gas supply, their surface and their history.

**Names bring the rules back in.** A learned state means nothing to a reader until it has a name, and the names came from the dominant rule label. So every statement in chemical words passed through the rules anyway.

**A caution on the prediction test.** All feature sets scored near chance. In an open cell fed from the gas, whether a carbon atom receives its next oxygen within 5 ps depends on an oxygen arriving from outside the 5 Å cutoff, which no descriptor of the carbon's own surroundings contains. The test shows that the learned state adds nothing. It does not show that the process is unpredictable.

## 5. Where a learned layer could still pay off

- **Quality control for new runs:** flagging environments the dictionary has not seen.
- **With far more events:** trajectories from a machine-learned interatomic potential in larger cells would supply the event counts that are missing here.
- **Averaging the descriptor over a few tenths of a ps before clustering,** so that thermal spread is removed before the mixture sees it. This was not tried.
- **Events first, states second:** detect each change of the bond graph, then group the changes by their local signature. The bond graph is discrete even where the states are a continuum.

## 6. What to carry forward

1. Set a validation gate before looking at new chemistry.
2. View atoms for every headline class.
3. Write the kill tests down before running them. Three tests ended a line of work in one day without argument.
4. Bootstrap over trajectories, not over atoms. It widened the uncertainty of one barrier from 0.02 to 0.05 eV.
5. Treat a zero count in a finely split state space as "fewer than about three".
6. Count the independent units before planning an analysis.
