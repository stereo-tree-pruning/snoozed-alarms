# All experiments

All results in `results/`, `tables/` and `figures/` come from these steps. Running a step again overwrites the stored results.

## Setup
Python 3.12; numpy 1.26, pandas 2.2, scipy, numba, scikit-learn, lightgbm 4.7, torch 2.5 (CUDA), transformers 4.46, vitaldb, matplotlib.
Tested on one laptop with a 6 GB GPU and 32 GB of memory.

## Data (public; not included)
- PhysioNet/CinC Challenge 2019, training sets A and B: `python src/download_physionet2019.py`
- VitalDB, PhysioNet copy, recordings with an arterial line in a fixed random order; stop after 1,500 saved files: `python src/fetch_vitaldb.py data/vitaldb 3600`
- eICU Collaborative Research Database Demo: put `vitalPeriodic.csv.gz` and `patient.csv.gz` in `data/eicu_demo`

## Checks that need no data (about 3 minutes)
    python src/test_floor.py
    python src/test_theory.py
    python src/exp_dismiss.py test
    python src/exp_alt.py test
    python src/exp_value.py test

## Order
1. `prep_physionet.py data A B`
2. `scorers_sepsis.py data {A,B} {0..4} news,lr,gbm,gru,tcn,transformer`, then `scorer_text.py data {A,B} {0..4}` (one at a time on a 6 GB GPU)
3. `exp_main.py results/main_A_gbm.csv A 0,1,2,3,4 gbm .05,.1,.2,.3 "12,3,6" 200` (same for B and the other models)
4. `exp_extra.py {referral,rotation,transfer,subgroup,ncal} {A,B} 0,1,2,3,4 gbm`
5. `exp_phase.py`, `exp_adv_final.py n m scan_reps final_reps`, `exp_grid.py`, `calib.py`
6. `run_ioh.sh` for both hypotension cohorts
7. `exp_dismiss.py {A,B,V,E} 0,1,2,3,4 gbm 200` (silences that end early)
8. `exp_alt.py {A,B,V,E} 0,1,2,3,4 gbm 200` (timer and fixed rounds; for A and B also the other models) and `exp_time.py {A,B,V,E} 0,1,2,3,4` (time since admission as the only score)
9. `exceed.py` (mean miss rate against the target in every setting that was run), `exp_stress.py {A,B,V} {0..4}` and `table_stress.py` (noisy scores, few calibration events; `stress`)
10. `exp_excess.py {A,B,V,E} gbm,...`, then `exp_excess.py sum` and `table_excess.py` (how far calibration without a certificate can exceed its target; `excess`)
11. `exp_online.py bound` (the online rule on random and adversarial sequences; no data needed), `exp_online.py run`, then `table_online.py` (event patients who change during use; `online`, `online_all`, `figures/figS1_online`)
12. `exp_value.py test` (random trajectories, no data needed), `exp_value.py {utility,testing} {A,B}`, `exp_value.py prep {V,E}`, `exp_value.py episodes {V,E}`, `exp_value.py spread {A,B,V,E}`, then `table_value.py` (alarms of graded value, all episodes of a patient, variation over splits; `utility`, `episodes`, `spread`)
13. `tables.py`, `figures.py`, `fig_flow.py` (`figures/fig5_flow`; its icons are not included)

`check_independent.py` recomputes the losses, counts and thresholds without `core.py` and compares them.
