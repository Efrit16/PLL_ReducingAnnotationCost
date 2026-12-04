# Partial label learning for building occupancy estimation with DT-CG

Code for the paper *Reducing Annotation Cost in Building Occupancy Estimation Through Partial Label Learning and Decision-Tree Candidate Generation* (M. Y. Efrit, M. Amayri, N. Bouguila; submitted to *Energy and Buildings*).

The single script `occupancy_pll_revised.py` builds the features, the time-blocked folds and the labeled seeds, generates DT-CG candidate sets, runs the four PLL methods (HTC-LTPLL, SoDisam, UCL, TERIAL; Algorithm 1 and Eqs. 7-16 of the paper) and the supervised baselines, and computes every table and statistic reported in the paper.

## Setup

```
pip install -r requirements.txt
```

Put the input CSVs in `data/` (see `data/README.md`). ROBOD is public; Floor S is available on institutional request.

## Reproducing the paper

In Spyder (or any IDE), edit the settings block at the top of the script (`IDE_MODE`, `IDE_DATA_DIR`, `IDE_MAIN_DIR`, ...) and run it. From a terminal, pass the mode as the first argument:

| Command | What it produces | Paper |
|---|---|---|
| `python occupancy_pll_revised.py revision --data-dir data` | Main run: all methods, budgets, candidate-set sources; folds, coverage, predictions, non-inferiority tests, tau sweep, protocol decomposition, SMOTE and class-weight sensitivity | Sections 6.1-6.6, 6.8-6.11; Tables 2-12, B.17-D.20 |
| `python occupancy_pll_revised.py hardlabel --data-dir data` | LR on DT-CG hard labels (needs the main run's `fold_metrics.csv`) | Section 6.1, Tables 10 and H.27 |
| `python occupancy_pll_revised.py r2 --data-dir data --main-dir results_revision4_paper --hl-dir results_revision4_paper/hardlabel --out-dir results_r2` | Forward holdout of the final period; coverage on held-out seed days; joint non-inferiority and convergence budgets; 95% intervals across budgets; tau trade-off tables; budget-to-effort table; random over-/undersampling and logit adjustment | Sections 5.1-5.2, 6.2, 6.6-6.10, 7.3; Tables 5, 7, 13-15, E.21-H.29 |
| `python occupancy_pll_revised.py tables --data-dir data` | Summary tables from existing results | |

The main run takes several hours on a laptop; `hardlabel` and the `tables`, `seedcov` and `holdout` parts of `r2` take minutes; the `imbalance` part of `r2` takes about an hour. Use `--datasets ROBOD_R1 ROBOD_R2 ...` to run a subset, and `--quick` for a fast smoke test.

All randomness is seeded from `master_seed = 2026`; each fold, budget and seed placement uses a derived seed, so results are reproducible. Candidate sets are regenerated deterministically and are not stored. `run_config.json` in each output folder records every setting.

## Results

`results/` contains, for the ROBOD rooms, the fold dates, per-fold metrics, candidate-set diagnostics by fold, class and budget, test-set predictions (`predictions_robod.csv.gz`), the forward-holdout results (`holdout_*_robod.*`), coverage on held-out seed days and the summary tables. Files derived from Floor S are not redistributed; they are available under the institutional agreement that covers the Floor S data.

## Citation

See `CITATION.cff`. Please cite the paper if you use this code.

## License

MIT (see `LICENSE`).
