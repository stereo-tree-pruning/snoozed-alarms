"""Stress test: when does conformal risk control on the snoozed loss exceed its target on real trajectories? Independent Gaussian noise is added to the logits of the real risk scores (sd = f times the sd of the logits),
so that scores cross thresholds more often, and the number of calibration events is varied. Fixed before the run.
usage: exp_stress.py COHORT SEED  -> results/stress_COHORT_SEED.csv"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
coh, seed = sys.argv[1], int(sys.argv[2]); c = C.CFG[coh]; H, h, k = c['H'], c['h'], c['k']; F = [0, .25, .5, 1, 2]; NC = [20, 50, 200]; AL = [.05, .1, .2]; REPS = 1000; out = []
z = np.load(os.path.join(C.D, 'scores', f'{coh}_{seed}_gbm.npz')); f = C.feat(coh); s = z['s' + coh].astype(np.float64); lo = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6))); sd = lo.std(); g = np.random.default_rng([seed, 5]); eps = g.standard_normal(len(lo)); days = np.diff(f['off']) * c['step_h'] / 24
for q in F:
    S = lo + q * sd * eps; v = np.flatnonzero(z['part'] == 1); Sv, ov = C.take(S, f['off'], v); G = C.make_grid(Sv, ov, f['on'][v].astype(np.int64), H, h); I = np.flatnonzero(z['part'] == 2); Sp, op = C.take(S, f['off'], I); e = f['on'][I].astype(np.int64); d = days[I]
    miss, cnt, _, _ = eval_snooze(Sp, op, e, G, k, H, h); pos = np.flatnonzero(e - h >= 0); L = miss[pos].astype(np.float64); E = envelope(L); non = float((L != E).any(1).mean()); rate = cnt.sum(0) / d.sum()
    for n in NC:
        if n > len(pos) - 50: continue
        r = np.random.default_rng([seed, n]); R = {(a, m): [] for a in AL for m in ('naive', 'env')}
        for _ in range(REPS):
            p = r.permutation(len(pos)); a_, t = p[:n], p[n:]; mt = L[t].mean(0); cn = (L[a_].sum(0) + 1) / (n + 1); ce = (E[a_].sum(0) + 1) / (n + 1)
            for a in AL:
                for m, x in (('naive', cn), ('env', ce)):
                    j = np.flatnonzero(x <= a)
                    if len(j): R[a, m].append((mt[j[-1]], rate[j[-1]]))
        for (a, m), x in R.items():
            if len(x) == REPS: x = np.array(x); out.append(dict(cohort=coh, seed=seed, noise=q, n=n, alpha=a, rule=m, miss=x[:, 0].mean(), se=x[:, 0].std() / REPS ** .5, alarms=x[:, 1].mean(), nonmono=non, events=len(pos)))
pd.DataFrame(out).to_csv(os.path.join(C.D, '..', 'results', f'stress_{coh}_{seed}.csv'), index=False); print(coh, seed, 'done', flush=True)
