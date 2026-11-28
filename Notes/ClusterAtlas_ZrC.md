# Cluster atlas, ZrC dictionary (Stage 3 GMM, 2026-08-28)

Source: `Cache/Stage3_Cluster/ZrC/Clusters.csv`, figures in `Figures/Stage3_Cluster/ZrC/`.
Fit: SOAP (r_cut 5 Å, n_max 6, l_max 4, sigma 0.5) on 281 433 environments from all 16
ZrC trajectories at 1 ps stride, L2-normalised, PCA per element (C 10, O 15, Zr 6
components), full-covariance Gaussian mixture, K from the held-out likelihood curve.

The "reading" column is an interpretation from mean coordination, depth and time. It
has not yet been checked by looking at trajectories. Coordination = bonded neighbours
under the Paper-1 cutoff (1.5 x covalent radii). Depth = distance from the slab
mid-plane along x (0 = bulk centre, ~6 Å = original surface, > 6 = oxide or gas).

## Macro-state rule

Components that share the dominant rule label and the rounded (Zr, C, O) coordination
are one macro-state. The macro-state name is the AutoName without the component index,
e.g. `C01_Lattice_Zr6C0O0` -> `Lattice_Zr6C0O0`. Stage 5 works on macro-states; the
component index stays available for finer questions.

## Carbon (K = 16)

| Component | N | Zr | C | O | Depth | Mean t (ps) | Reading |
|---|---|---|---|---|---|---|---|
| C01 | 35 026 | 6.0 | 0 | 0 | 1.3 | 65 | Bulk carbide C |
| C15 | 12 340 | 6.0 | 0 | 0 | 3.4 | 44 | Sub-surface lattice C before the front arrives |
| C03 | 9 057 | 5.7 | 0 | 0 | 3.5 | 73 | Lattice C at the interface, one Zr neighbour part-time lost |
| C13 | 6 994 | 5.5 | 0 | 0 | 3.6 | 99 | Lattice C behind the front, late |
| C11 | 2 950 | 5.3 | 0 | 0 | 3.5 | 68 | Same family as C13, mixed with the bulk blob on the UMAP |
| C00 | 1 912 | 4.9 | 0 | 0 | 5.5 | 48 | Surface C on the pristine (100) face, 5 Zr, no O |
| C08 | 5 368 | 5.0 | 0 | 1 | 5.8 | 36 | Surface C with one O neighbour: the O-loaded cage, early |
| C04 | 2 843 | 4.7 | 0 | 1 | 5.9 | 60 | Same with a Zr lost (31 % Displaced): extrusion onset |
| C12 | 2 161 | 5.0 | 0 | 1 | 4.5 | 74 | Lattice C with a sub-surface O neighbour behind the front |
| C09 | 1 562 | 4.9 | 0 | 2 | 6.4 | 47 | Surface C with two O neighbours (Paper 1: the pre-desorption state) |
| C07 | 3 691 | 5.0 | 1 | 0 | 3.4 | 99 | Chain C still in its Zr cage on the carbide side (chain anchor) |
| C14 | 2 160 | 4.6 | 1 | 0 | 4.3 | 99 | Chain anchor, one Zr short |
| C06 | 2 633 | 4.2 | 2.2 | 0 | 4.4 | 101 | Chain interior, two C neighbours |
| C10 | 1 165 | 2.5 | 1.5 | 0 | 6.1 | 96 | Chain segment inside the oxide, few Zr |
| C02 | 2 212 | 3.9 | 1.2 | 1.2 | 5.3 | 97 | Chain terminus with one O: carbonyl terminus |
| C05 | 1 963 | 2.1 | 0.8 | 1.7 | 7.0 | 97 | Chain terminus (77 % Chain, 22 % Displaced) carrying one or two O with 1-3 Zr, inside the oxide, late (median 104 ps): the oxidised chain end |

## Oxygen (K = 20)

| Component | N | Zr | C | O | Depth | Mean t (ps) | Reading |
|---|---|---|---|---|---|---|---|
| O01, O10, O16 | 14 434 | 2.0 | 0 | 0 | 8.1-10.3 | 68-106 | Bridging O in the outer oxide |
| O11, O12 | 10 620 | 2.8-3.1 | 0 | 0 | 7.6-8.5 | 99-110 | Three-coordinate O in the oxide |
| O06, O19 | 9 682 | 2.8-3.3 | 0 | 0 | 5.9 | 98-105 | Three-coordinate O at the interface |
| O17, O02 | 8 570 | 3.7-4.3 | 0 | 0 | 5.2-5.8 | 55-73 | Four-coordinate O at the carbide interface (O in a near-lattice anion site) |
| O09, O07, O04 | 12 789 | 2.5-3.2 | 1 | 0 | 5.2-7.1 | 20-103 | O bonded to a lattice C and 3 Zr: the O-loaded cage (O07 is the early population) |
| O18 | 4 063 | 2.2 | 1 | 0 | 6.6 | 84 | O on C with two Zr |
| O14 | 2 199 | 1.2 | 1 | 0 | 7.7 | 102 | Carbonyl O on a chain terminus, little Zr |
| O05, O08 | 5 428 | 0-0.2 | 0 | 1-1.2 | 14.6-17.3 | 61-69 | O2 in the gas |
| O13, O00 | 6 587 | 1.8 | 0 | 0.8-1 | 8.1-10.4 | 51-110 | O2 adsorbed across two Zr |
| O15 | 2 831 | 1.0 | 0 | 0.9 | 11.4 | 84 | O2 adsorbed end-on, one Zr |
| O03 | 753 | 0.9 | 0.4 | 0.6 | 9.0 | 39 | Catch-all for sparse gas-region O: O2 gas (176), O2 on one Zr (132), O on a C with 0-1 Zr (200, includes the CO molecules caught before removal). Not a discovery, a low-density background component. |

## Zirconium (K = 19)

| Component | N | Zr | C | O | Depth | Mean t (ps) | Reading |
|---|---|---|---|---|---|---|---|
| Zr04 | 33 088 | 12 | 6 | 0 | 1.3 | 64 | Bulk carbide Zr |
| Zr05, Zr12 | 16 621 | 10.8-11.9 | 6-6.3 | 0 | 2.3-3.2 | 49-80 | Sub-surface carbide Zr |
| Zr09 | 559 | 8.0 | 5 | 0 | 5.8 | 1.8 | Pristine surface Zr, first picoseconds only |
| Zr15, Zr01, Zr03 | 17 104 | 10-11 | 5-6.5 | 0.8-1 | 3.2-3.7 | 55-95 | Carbide Zr with one O neighbour |
| Zr06, Zr11, Zr10, Zr17, Zr16 | 19 689 | 8-9.6 | 3.5-5.7 | 1.7-3.7 | 4-6 | 16-106 | Interface Zr, mixed C and O cage |
| Zr08, Zr18, Zr02, Zr07 | 11 851 | 5.7-8.4 | 1-3 | 4-5.3 | 6.1-7.5 | 74-98 | Oxide-side Zr keeping 1-3 C contacts |
| Zr13, Zr14, Zr00 | 10 528 | 3.6-6.2 | 0-0.3 | 5.3-5.7 | 7.9-9.8 | 92-110 | Oxide Zr, ZrO2-like, no C |

## Validation-gate checklist (HANDOFF)

| Target | Found as | Status |
|---|---|---|
| Lattice C | C01, C15, C03, C13, C11 | yes |
| Chain C | C07, C14, C06, C10 | yes |
| Carbonyl termini | C02 (C side), O14 (O side) | yes |
| Scale O | O01/O10/O16, O11/O12, O06/O19, O17/O02 | yes |
| Gas species | O2: O05, O08. CO leaves as `C:Chain_O2>Removed + O:O_onC>Removed` / `C:Lattice_O2>Removed + O:O_onC>Removed` in the 50 fs series (Stage 5) | yes |
| Paper-1 counts at 140 ps | chain C 36/34/49/70 vs 35/31/48/69; gas C = ledger + the five known artifact deletions | passed 2026-08-28 |

## Open questions

- (answered 2026-08-28) O03 is the sparse gas-region background component; C05 is the oxidised chain end. See the tables.
- The many O_scale and Zr sub-components differ mostly in depth and time. Decide whether depth is a state variable we want (front position) or a nuisance to merge.
