#!/bin/bash
# Hypotension cohorts, end to end. usage: run_ioh.sh  (V needs data/vitaldb/min, E needs data/eicu_demo)
cd "$(dirname "$0")"; PY=${P:-python}; R=../results; L=$R/logs; export NUMBA_NUM_THREADS=3
r(){ "$PY" -W ignore -X utf8 "$@" || echo "FAILED $*"; }
rm -f ../data/scores/[VE]_*.npz $R/main_[VE]_*.csv $R/sweep_[VE].csv
r prep_ioh.py V; r prep_ioh.py E
( for s in 0 1 2 3 4; do r scorers_ioh.py V $s map,lr,gbm; done ) & ( for s in 0 1 2 3 4; do r scorers_ioh.py E $s map,lr,gbm; done; for s in 0 1 2 3 4; do r scorers_ioh.py E $s gru; r scorers_ioh.py V $s gru; done ) & wait
r exp_main.py $R/main_V_gbm.csv V 0,1,2,3,4 gbm .05,.1,.2,.3 "15,2,10" 200 &
r exp_main.py $R/main_V_oth.csv V 0,1,2,3,4 map,lr,gru .05,.1,.2,.3 "15,2,10" 100 &
r exp_main.py $R/main_E_all.csv E 0,1,2,3,4 gbm,map,lr,gru .05,.1,.2,.3 "12,1,6" 200 &
r exp_main.py $R/sweep_V.csv V 0,1,2,3,4 gbm .1 "15,2,0;15,2,3;15,2,6;15,2,9;15,2,12;15,2,13;15,2,14;15,2,16;15,2,20;15,2,30" 100 & wait
r calib.py $R/calib_VE.csv V,E 0,1,2,3,4 map,lr,gbm,gru
r exp_extra.py referral V 0,1,2,3,4 gbm
echo finished
