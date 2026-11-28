# Graveyard

Things we tried and dropped. Keep the code (move the file here, prefix with the date),
keep the reason. Nothing in this folder is imported by `Pipeline/`.

| Date | What | Why dropped | Where |
|---|---|---|---|
| 2026-08-28 | HDBSCAN as the Stage-3 clustering method (eom/leaf, min_samples 5-25, min_cluster_size 0.5-1 %, 5-15 PCs) | 27-66 % of C and 42-53 % of Zr environments end up as noise in every setting: the interface is a broad continuum without a density peak, so the interface-lattice states never become clusters. Replaced by a Gaussian mixture (assigns everything, log-density as outlier score). Still callable via `Stage3_Cluster.py --method hdbscan`. | `20260828_HdbscanSweep.py`, results in `20260828_HdbscanSweep.csv` |
