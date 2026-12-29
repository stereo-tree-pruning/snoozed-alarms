"""Silences that end early: staff dismiss them, or a higher score breaks through. usage: exp_dismiss.py COHORT seeds model reps
Every policy raises an alarm at t if s_t >= threshold and the current silence is over; the silence after an alarm at t lasts at most k steps.
fixed: always k steps | random: uniform on 0..k | break: ends when the score is a tenth of the grid above the score of the last alarm
worst: for every trajectory the lengths that hide the window if any lengths do (closed form below)
The threshold comes from the snoozed loss of the fixed policy (naive), its envelope, the envelope of the worst policy (any), or the shortened window; the last two cover all these policies"""
import sys, os, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
@njit(parallel=True, cache=True)
def policies(S, off, e, G, k, H, h, U, mode):
    N = len(off) - 1; M = len(G); miss = np.zeros((N, M), np.uint8); cnt = np.zeros((N, M), np.int32); b = M // 10
    for i in prange(N):
        a = off[i]; T = off[i + 1] - a; lo = max(0, e[i] - H); hi = e[i] - h; r = np.empty(T, np.int64)
        for t in range(T): r[t] = np.searchsorted(G, S[a + t], side='right')
        for j in range(M):
            nxt = 0; hit = False; last = 0; prev = -10 ** 6
            for t in range(T):
                if r[t] <= j: continue
                if mode == 2:                                               # worst case: before the window every crossing raises an alarm (length 0), the last one lasts k
                    if t < lo: prev = t; cnt[i, j] += 1
                    elif t > prev + k and t <= hi: hit = True
                    continue
                if t >= nxt or (mode == 1 and r[t] >= last + b):
                    cnt[i, j] += 1; last = r[t]; nxt = t + 1 + (U[a + t] if mode == 0 else k)
                    if lo <= t <= hi: hit = True
            miss[i, j] = e[i] >= 0 and not hit
    return miss, cnt
def brute(s, e, lam, k, H, h):
    """is there a sequence of lengths in 0..k that hides the window? search over all of them"""
    T = len(s); lo = max(0, e - H); hi = e - h
    def go(t):
        while t < T and s[t] < lam: t += 1
        if t >= T or t > hi: return True
        if t >= lo: return False
        return any(go(t + 1 + c) for c in range(k + 1))
    return go(0)
if __name__ == '__main__':
    if sys.argv[1] == 'test':
        g = np.random.default_rng(0); n = 0
        for _ in range(4000):
            T = int(g.integers(4, 13)); s = np.round(g.random(T), 1); H = int(g.integers(1, T)); h = int(g.integers(0, H + 1)); e = int(g.integers(h, T)); k = int(g.integers(0, 5)); G = np.r_[-np.inf, np.unique(s)]; off = np.array([0, T]); en = np.array([e]); m, _ = policies(s, off, en, G, k, H, h, np.zeros(T, np.int64), 2); w = eval_window(s, off, en, G, H, h, k)
            u = g.integers(0, k + 1, T); m0, _ = policies(s, off, en, G, k, H, h, u, 0); m1, _ = policies(s, off, en, G, k, H, h, u, 1); mf = eval_snooze(s, off, en, G, k, H, h)[0]
            for j, l in enumerate(G):
                assert m[0, j] == brute(s, e, l, k, H, h); assert max(m0[0, j], m1[0, j], mf[0, j]) <= m[0, j]
                if k < min(e, H) - h + 1 or e - H <= 0: assert m[0, :j + 1].max() <= w[0, j]; n += 1      # envelope of the worst policy <= shortened window
        print('worst policy equals exhaustive search and bounds the other policies; its envelope is bounded by the shortened window;', n, 'comparisons'); sys.exit()
    coh, seeds, model, REPS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); cf = C.CFG[coh]; H, h, k = cf['H'], cf['h'], cf['k']; R = os.path.join(C.D, '..', 'results')
    with open(f'{R}/dismiss_{coh}_{model}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow('cohort seed model alpha rule policy miss alarms_per_day exceed'.split())
        for s in map(int, seeds.split(',')):
            S, off, e, G, _ = C.load(coh, s, model, H=H, h=h); pos = np.flatnonzero(e - h >= 0); days = np.diff(off) * cf['step_h'] / 24; U = np.random.default_rng(s).integers(0, k + 1, len(S)); L, cnt, _, _ = eval_snooze(S, off, e, G, k, H, h)
            P = dict(fixed=(L, cnt), random=policies(S, off, e, G, k, H, h, U, 0), **{'break': policies(S, off, e, G, k, H, h, U, 1)}, worst=policies(S, off, e, G, k, H, h, U, 2)); LL = dict(naive=L[pos], envelope=envelope(L[pos]), any=envelope(P['worst'][0][pos]), window=eval_window(S, off, e, G, H, h, k)[pos]); rng = np.random.default_rng(7); o = {}
            for _ in range(REPS):
                p = rng.permutation(len(pos)); c, q = p[:len(p) // 2], p[len(p) // 2:]
                for al in (.05, .1, .2):
                    for r, l in LL.items():
                        j = crc(l[c], al)
                        for n, (m, a) in P.items(): o.setdefault((al, r, n), []).append((m[pos[q], j].mean() if j >= 0 else np.nan, a[:, j].sum() / days.sum() if j >= 0 else np.nan))
            for (al, r, n), v in o.items(): v = np.array(v); w.writerow([coh, s, model, al, r, n, *np.nanmean(v, 0).round(5), np.nanmean(v[:, 0] > al).round(3)])
    print(coh, 'done')
