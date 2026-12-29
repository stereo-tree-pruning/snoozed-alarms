"""Proposition 6: how far can calibration without a certificate exceed its target? l = miss loss without a silence, L = snoozed loss, E = its envelope, u = loss on the window without its first k steps; l <= L <= E <= u.
CRC on L and CRC on l followed by the silence both have risk at most alpha + delta, delta = E[(u - l)(threshold of CRC on l)]; delta_env uses E instead of u. Same splits as exp_main.py. At hospital B, 8 windows end after the record (assumption of Theorem 5 not met); there u is raised to E, which keeps the bound valid.
usage: exp_excess.py COHORT MODELS; exp_excess.py sum"""
import sys, os, glob, json, numpy as np, pandas as pd; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_); R = os.path.join(H_, '..', 'results')
if sys.argv[1] == 'sum':
    d = pd.concat(map(pd.read_csv, sorted(glob.glob(os.path.join(R, 'excess_*.csv'))))); g = d.groupby(['cohort', 'model', 'k', 'alpha']).mean(numeric_only=True).drop(columns='seed').reset_index(); g['bound'] = g.alpha + g.delta; print(g.round(4).to_string())
    m = g[g.model == 'gbm']; N = dict(settings=len(g), max_delta=float(g.delta.max()), max_delta_env=float(g.delta_env.max()), over_after=int((g.after > g.alpha).sum()), max_after_excess=float((g.after - g.alpha).max()), over_naive=int((g.naive > g.alpha).sum()), bound_broken=int(((g.after > g.bound) | (g.naive > g.bound)).sum()), gbm={f'{r.cohort}|{r.k}|{r.alpha}': {c: round(float(r[c]), 4) for c in ('delta', 'delta_env', 'naive', 'after', 'plain')} for _, r in m.iterrows()}); json.dump(N, open(os.path.join(R, 'numbers_excess.json'), 'w'), indent=1); print({k: v for k, v in N.items() if k != 'gbm'}); sys.exit()
from core import *; import cohort as C
coh, models = sys.argv[1:3]; c0 = C.CFG[coh]; H, h, W = c0['H'], c0['h'], c0['H'] - c0['h'] + 1; out = []
for model in models.split(','):
    for seed in range(5):
        S, off, e, G, _ = C.load(coh, seed, model); pos, neg = np.flatnonzero(e - h >= 0), np.flatnonzero(e < 0); Sp, op = C.take(S, off, pos); ep = e[pos]; l = eval_window(Sp, op, ep, G, H, h, 0)
        for k in sorted({3, c0['k'], W - 1}):
            L = eval_snooze(Sp, op, ep, G, k, H, h)[0]; E = envelope(L); u = eval_window(Sp, op, ep, G, H, h, k); full = ep - h < np.diff(op); assert (l <= L).all() and (E <= u)[full].all(); u[~full] = np.maximum(u, E)[~full]; rng = np.random.default_rng(7); A = {a: [] for a in (.05, .1, .2)}
            for r in range(200):
                p = rng.permutation(len(pos)); rng.permutation(neg); c, t = p[:len(p) // 2], p[len(p) // 2:]
                for a in A:
                    j, i = crc(l[c], a), crc(L[c], a)
                    if j >= 0: assert i <= j; A[a].append((u[t, j].mean() - l[t, j].mean(), E[t, j].mean() - l[t, j].mean(), L[t, i].mean(), L[t, j].mean(), l[t, j].mean()))
            for a, x in A.items():
                if len(x) == 200: out.append(dict(zip(('cohort', 'model', 'seed', 'k', 'alpha', 'delta', 'delta_env', 'naive', 'after', 'plain'), (coh, model, seed, k, a, *np.mean(x, 0)))))
pd.DataFrame(out).to_csv(os.path.join(R, f'excess_{coh}.csv'), index=False); print(coh, len(out))
