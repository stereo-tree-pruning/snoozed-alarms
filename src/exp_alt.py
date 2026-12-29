"""Two alternatives a reader may ask for, on the same splits as exp_main.py. usage: exp_alt.py COHORTS seeds models [reps]   |   exp_alt.py test
timer : ignores the scores and raises an alarm every P steps from a random first step. The probability that it misses the window I is max(0, 1 - |I|/P), which grows with P, so conformal
        risk control applies to it directly and chooses P. A score-free rule needs at least (1-alpha)/W alarms per step, since an alarm is timely for at most W onsets
rounds: time is cut into blocks of k+1 steps; at the last step of a block an alarm is raised if any score of the block reached the threshold. The alarm sets are nested, so no envelope is needed
record: inside a block an alarm is raised at every score that reaches the threshold and exceeds all earlier scores of the block. Nested too; a higher score breaks the silence
Settings (blocks of k+1 steps from the start of the record, periods 1..400) were fixed before the first run."""
import sys, os, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
@njit(parallel=True, cache=True)
def nested(S, off, e, G, k, H, h, mode):
    N = len(off) - 1; M = len(G); miss = np.zeros((N, M), np.uint8); cnt = np.zeros((N, M), np.int32); tim = np.zeros((N, M), np.int32); lead = np.full((N, M), -1, np.int32)
    for i in prange(N):
        a = off[i]; T = off[i + 1] - a; lo = max(0, e[i] - H); hi = e[i] - h; m = -np.inf
        for t in range(T):
            if t % (k + 1) == 0: m = -np.inf
            new = S[a + t] > m; m = max(m, S[a + t])
            if mode == 0 and t % (k + 1) != k or mode == 1 and not new: continue
            for j in range(M):
                if G[j] > m: break
                cnt[i, j] += 1
                if e[i] >= 0 and lo <= t <= hi:
                    tim[i, j] += 1
                    if lead[i, j] < 0: lead[i, j] = e[i] - t
        for j in range(M): miss[i, j] = 1 if e[i] >= 0 and tim[i, j] == 0 else 0
    return miss, cnt, tim, lead
P = np.arange(1, 401)
def timer_loss(off, e, H, h):
    lo = np.maximum(0, e - H); hi = np.minimum(e - h, np.diff(off) - 1); return np.maximum(0., 1 - (hi - lo + 1)[:, None] / P)
def test():
    g = np.random.default_rng(0)
    for _ in range(300):      # nested policies against a direct implementation; timer loss against all first steps
        T = int(g.integers(10, 30)); H = int(g.integers(1, 8)); h = int(g.integers(0, H + 1)); e = int(g.integers(h, T)); k = int(g.integers(0, 6)); s = np.round(g.random(T), 1); G = np.r_[-np.inf, np.unique(s)]; off = np.array([0, T]); en = np.array([e])
        for mode in (0, 1):
            m, c, q, l = nested(s, off, en, G, k, H, h, mode)
            for j, x in enumerate(G):
                A = [t for t in range(T) if (t % (k + 1) == k and max(s[t - k:t + 1]) >= x if mode == 0 else s[t] >= x and all(s[t] > s[u] for u in range(t - t % (k + 1), t)))]; I = [t for t in A if max(0, e - H) <= t <= e - h]; assert (m[0, j], c[0, j], q[0, j]) == (not I, len(A), len(I)); assert l[0, j] == (e - I[0] if I else -1)
            assert (np.diff(m[0].astype(int)) >= 0).all()
        L = timer_loss(off, en, H, h)[0]
        for p in (1, 2, 5, 9, 14): hit = [any(max(0, e - H) <= t <= e - h for t in range(f, T, p)) for f in range(p)]; assert abs(1 - np.mean(hit) - L[p - 1]) < 1e-12
    print('ok')
if __name__ == '__main__':
    if sys.argv[1] == 'test': test(); sys.exit()
    cohs, seeds, models = sys.argv[1:4]; REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 200; AL = (.05, .1, .2); R = os.path.join(C.D, '..', 'results')
    for coh in cohs.split(','):
        cf = C.CFG[coh]; H, h, k = cf['H'], cf['h'], cf['k']; st = cf['step_h']
        for model in models.split(','):
            with open(f'{R}/alt_{coh}_{model}.csv', 'w', newline='') as f:
                w = csv.writer(f); w.writerow('cohort seed model k alpha rule feasible miss miss_max exceed alarms_per_day precision lead_h period'.split())
                for s in map(int, seeds.split(',')):
                    S, off, e, G, _ = C.load(coh, s, model, H=H, h=h); days = np.diff(off) * st / 24; pos = np.flatnonzero(e - h >= 0); neg = np.flatnonzero(e < 0); KS = sorted({k, H - h}); tl = timer_loss(off, e, H, h)
                    for kk in KS:
                        E = {'envelope': eval_snooze(S, off, e, G, kk, H, h), 'rounds': nested(S, off, e, G, kk, H, h, 0), 'record': nested(S, off, e, G, kk, H, h, 1)}; LL = {n: envelope(v[0][pos]) for n, v in E.items()}; rng = np.random.default_rng(7); o = {}
                        for _ in range(REPS):
                            p = rng.permutation(len(pos)); c, t = p[:len(p) // 2], p[len(p) // 2:]; q = rng.permutation(neg)[len(neg) // 2:]; T = np.r_[pos[t], q]; dy = days[T].sum()
                            for al in AL:
                                for n, L in LL.items():
                                    j = crc(L[c], al); a = o.setdefault((al, n), [])
                                    if j < 0: a.append([0] + [np.nan] * 5); continue
                                    m, cn, ti, le = E[n]; l = le[pos[t], j]; a.append([1, m[pos[t], j].mean(), cn[T, j].sum() / dy, ti[T, j].sum() / max(1, cn[T, j].sum()), np.median(l[l >= 0]) * st, np.nan])
                                if kk == KS[0]: j = crc(tl[pos[c]], al); a = o.setdefault((al, 'timer'), []); a.append([1, tl[pos[t], j].mean(), 24 / st / P[j], np.nan, np.nan, P[j]] if j >= 0 else [0] + [np.nan] * 5)
                        for (al, n), a in o.items():
                            a = np.array(a, float); F = a[:, 0].mean(); b = a[a[:, 0] > 0]
                            if len(b): m = b[:, 1:].mean(0); w.writerow([coh, s, model, kk, al, n, round(F, 3), round(m[0], 5), round(b[:, 1].max(), 4), round((b[:, 1] > al).mean(), 3), *m[1:].round(5)])
                            else: w.writerow([coh, s, model, kk, al, n, 0] + [''] * 7)
            print(coh, model, 'done', flush=True)
