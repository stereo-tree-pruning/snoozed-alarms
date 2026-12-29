"""How much of the certificate does the clock alone give? The score of step t is the share of training stays still observed at t whose useful window contains t (moving average over five
steps), so it uses only the time since the start of the record. Same grids, splits and rules as the main experiment. usage: exp_time.py COHORT seeds [reps]"""
import sys, os, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
coh, seeds = sys.argv[1:3]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200; cf = C.CFG[coh]; H, h, k0, st = cf['H'], cf['h'], cf['k'], cf['step_h']; f = C.feat(coh); off, on = f['off'], f['on'].astype(int); n = np.diff(off); R = os.path.join(C.D, '..', 'results')
with open(f'{R}/time_{coh}.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow('cohort seed k alpha feasible miss alarms_per_day'.split())
    for s in map(int, seeds.split(',')):
        part = np.load(os.path.join(C.D, 'scores', f'{coh}_{s}_gbm.npz'))['part']; tr = np.flatnonzero(part == 0); T = n.max(); c = np.zeros(T + 1); r = np.zeros(T + 1)
        for i in tr:
            r[0] += 1; r[n[i]] -= 1
            if on[i] - h >= 0: a, b = max(0, on[i] - H), min(on[i] - h, n[i] - 1); c[a] += 1; c[b + 1] -= 1
        c, r = c.cumsum()[:T], r.cumsum()[:T]; ma = lambda v: np.convolve(np.pad(v, 2, 'edge'), np.ones(5) / 5, 'valid'); g = ma(c) / np.maximum(ma(r), 1); rng0 = np.random.default_rng(0); S = np.concatenate([g[:m] for m in n]) + 1e-12 * rng0.random(off[-1])
        v = np.flatnonzero(part == 1); Sv, ov = C.take(S, off, v); G = C.make_grid(Sv, ov, on[v], H, h); I = np.flatnonzero(part == 2); Sp, op = C.take(S, off, I); e = on[I].astype(np.int64); days = np.diff(op) * st / 24; pos = np.flatnonzero(e - h >= 0); neg = np.flatnonzero(e < 0)
        for k in sorted({k0, H - h}):
            m, cn, _, _ = eval_snooze(Sp, op, e, G, k, H, h); L = envelope(m[pos]); rng = np.random.default_rng(7); o = {}
            for _ in range(REPS):
                p = rng.permutation(len(pos)); a, t = p[:len(p) // 2], p[len(p) // 2:]; q = rng.permutation(neg)[len(neg) // 2:]; T_ = np.r_[pos[t], q]
                for al in (.05, .1, .2): j = crc(L[a], al); o.setdefault(al, []).append([1, m[pos[t], j].mean(), cn[T_, j].sum() / days[T_].sum()] if j >= 0 else [0, np.nan, np.nan])
            for al, x in o.items(): x = np.array(x); w.writerow([coh, s, k, al, x[:, 0].mean(), *np.nanmean(x[:, 1:], 0).round(5)])
print(coh, 'done')
