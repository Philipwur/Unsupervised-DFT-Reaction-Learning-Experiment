# Post-mortem

Notes to myself on why the unsupervised pipeline didn't pay off, written after the fact. This covers ZrC only. The first three sections are what I measured. Section 4 is my reading of why, and I haven't tested it separately.

## 1. Where it ended up

The pipeline worked as an instrument. Without being told what a chain carbon or a gas carbon is, it reproduced the Paper 1 carbon counts to within 5 atoms out of 183.

It didn't discover anything. I fixed three tests in advance and all three came out negative.

Wherever the learned states and the bond rules disagreed and I went to look at the atoms, the bond rules were right. A few early claims about mechanism that came out of the learned states had to be withdrawn after those checks.

So the bond rules became the main classifier again and the learned states stayed on as an independent check.

A fair amount survived: the trajectory reader, the per-frame atom table, the 0.2 ps persistence rule, the validation gate, bootstrapping over whole trajectories, and the habit of looking at events before believing them.

## 2. What I measured

It found the known states without help: bulk, sub-surface and surface carbon, carbon with one or two oxygens, chain anchors, chain interiors, carbonyl ends, gas and adsorbed O₂. The carbon states agreed with the rule labels to 0.98 on average.

I also built a version with no labels anywhere, which merges mixture components purely by how fast atoms flip back and forth between them. It passed the same gate: 36 / 34 / 49 / 70 chain carbons against 35 / 31 / 48 / 69.

HDBSCAN failed on day one. It left 27 to 66 % of carbon and 42 to 53 % of zirconium environments unassigned under every setting I tried.

The fine states flicker. 60 % of all transitions at the finest level were thermal back-and-forth, and 20 to 40 % reversed within 1 ps. Coarsening to chemical families took one trajectory from 1018 transitions to 374.

Event counts depend on the settings. Of 27 event classes, 12 keep their count within 20 % whatever I change and 11 move by 40 % or more. The zirconium side never became usable. Its main barrier came out anywhere between 0.07 and 0.19 eV depending on the dictionary.

No lift over bond counts. Predicting whether an oxygen-loaded lattice carbon gains a second oxygen within 5 ps, with validation grouped by atom: bond counts alone gave an AUC of 0.532, counts plus depth 0.562, and adding the learned state 0.530.

One thing it can do that rules can't is flag a structure it hasn't seen. I fed it an ideal cubic oxycarbide cell, and it landed in the lowest 0.3 % of the density.

## 3. How unsupervised was it really

Not very. These are the choices I had to make by hand before the output read as chemistry:

| Choice | Value |
|---|---|
| How long a change must last to count | 0.2 ps. This one moves the counts the most |
| Flicker guard | a bond count has to change by 0.5 |
| Level of states | chemically named families, which use the bond rule |
| Splitting mixed states | threshold 0.7 on two bond counts |
| Merging in the label-free version | reversal score 0.3. At 0.4 almost nothing merges, at 0.2 the gate breaks |
| Linking changes into events | within 0.3 ps and 3.5 Å |
| Number of states | 95 % of the held-out likelihood gain |
| Descriptor | I varied cutoff and width, never n_max and l_max |

## 4. Why I think it went this way

**The chemistry is discrete and the descriptor isn't.** A reaction in these cells is an atom gaining or losing a neighbour. A bond count records exactly that. A SOAP vector records it too, along with everything else about the neighbourhood, and at 900 to 1300 K "everything else" is mostly thermal wobble and how deep the atom sits. The 0.98 agreement tells me the learned states are roughly the rule labels with extra subdivisions. Subdivisions can only add information inside a rule class, and the prediction test says there isn't any there.

**Clustering wants density peaks and a growing interface doesn't have them.** Density clustering assumes states that the system keeps coming back to. At a driven interface each atom passes through its environments once, on the way from carbide to oxide or gas. The in-between environments are short-lived and rare, so they are low density by construction. HDBSCAN calling them noise is HDBSCAN working correctly on data that doesn't suit it. A mixture papers over this by tiling the cloud, and then atoms near a tile border cross it by vibrating. That explains the flicker, and it explains why only the states with a real gap between them (lattice, chain, gas) were stable.

**Lots of states and few events gives you false zeros.** With around 20 states per element there are hundreds of possible transitions, and most of them have fewer than 12 events. Ten events means about 30 % counting error before anything else goes wrong. Zero observed events still allows three at the 95 % level. With this little data, a few coarse states defined up front are the safer choice.

**I had less data than it looked like.** The clustering saw a few hundred thousand environments, which feels like plenty. But for any statement about temperature the independent unit is the trajectory, and I have four per temperature. Atoms in the same cell share a gas supply, a surface and a history.

**The names bring the rules back in anyway.** A learned state means nothing to a reader until it has a name, and I named them after their dominant rule label. So every sentence in chemical words went through the rules regardless.

**The prediction test needs a caveat.** Everything scored near chance, including plain bond counts. In an open cell fed from the gas, whether a carbon gets its next oxygen within 5 ps probably depends on an O₂ arriving from outside the 5 Å cutoff, and no descriptor of the carbon's own surroundings can know that. The test shows the learned state adds nothing. It doesn't show the process can't be predicted.

## 5. Where I'd still use it

- As quality control on new runs, flagging environments the dictionary hasn't seen.
- With far more events. A machine-learned potential in bigger cells would give the event counts I'm missing here.
- With the descriptor averaged over a few tenths of a ps before clustering, so the thermal spread is gone before the mixture sees it. I never tried this.
- Events first, states second. Detect every change in the bond graph, then group the changes by what the surroundings look like. The bond graph is discrete even where the states are a smear.

## 6. What I'm keeping

1. Set a validation gate before looking for anything new.
2. Look at the atoms for every headline result.
3. Write the kill tests down before running them. Three tests ended this line of work in a day, with no arguing afterwards.
4. Bootstrap over trajectories, not atoms. It widened the uncertainty on one barrier from 0.02 to 0.05 eV.
5. Treat a zero count in a finely split state space as "fewer than about three".
6. Count the independent units before planning the analysis.
