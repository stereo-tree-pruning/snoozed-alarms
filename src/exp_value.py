"""Certificates for graded losses (Theorem "General value"): an alarm at step t is worth g(t) in [0,1] for an event, the loss of a stay is one minus the mean over its events of the best value among its alarms.
usage: exp_value.py test | utility COHORT | testing COHORT | prep V|E | episodes V|E | spread COHORT | sum
utility : the value is the reward of a correct prediction in the PhysioNet/CinC 2019 challenge: 0 at 12 hours before the onset, 1 at 6 hours, falling to 0 three hours after it
prep    : all episodes of hypotension of a patient. Monitoring starts after 10 valid steps with mean pressure >= 65, stops at an onset (first of two steps below 65) and starts afresh after the next 10 such steps. New gradient boosting on all segments of the training patients (the split of scorers_ioh.py)
episodes: loss of a patient = share of the episodes missed; or the number missed minus alpha times the number of episodes, first 10 episodes of a patient, which controls the ratio of the two expectations
testing : fixed-sequence testing for the challenge's value curve, added after the results of utility had been seen
spread  : standard deviations over splits and ranges over seeds for the main table
Settings and levels were fixed before the first run."""
import sys, os, glob, json, numpy as np, pandas as pd; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_); R = os.path.join(H_, '..', 'results'); D = os.path.join(H_, '..', 'data')
from core import *; import cohort as C; from numba import njit, prange
@njit(cache=True)
def value(d):   # d: hours before the onset
    return (12 - d) / 6 if 6 <= d <= 12 else (d + 3) / 9 if -3 <= d < 6 else 0.
@njit(parallel=True, cache=True)
def graded(S, off, e, G, k, V):
    """loss of the snoozed rule, loss without a silence, upper bound from g^-; V: N x steps table of values is replaced by V[i, d], d = steps before the onset (0 beyond the table)"""
    N = len(off) - 1; M = len(G); L = np.zeros((N, M)); l0 = np.zeros((N, M)); up = np.zeros((N, M)); m = V.shape[1]
    for i in prange(N):
        if e[i] < 0: continue
        a = off[i]; T = off[i + 1] - a; g = np.zeros(T); gm = np.zeros(T)
        for t in range(T): d = e[i] - t; g[t] = V[i, d] if 0 <= d < m else 0.
        for t in range(T):
            x = g[t]
            for u in range(max(0, t - k), t): x = min(x, g[u])
            gm[t] = x
        for j in range(M):
            nxt = 0; b = 0.; b0 = 0.; bu = 0.
            for t in range(T):
                if S[a + t] >= G[j]:
                    b0 = max(b0, g[t]); bu = max(bu, gm[t])
                    if t >= nxt: b = max(b, g[t]); nxt = t + k + 1
            L[i, j] = 1 - b; l0[i, j] = 1 - b0; up[i, j] = 1 - bu
    return L, l0, up
def crcB(L, al, B=1.):
    r = (L.sum(0) + B) / (len(L) + 1); ok = np.flatnonzero(r <= al + 1e-12); return ok[-1] if len(ok) else -1
def ltt(L, al, delta):
    """fixed-sequence testing from the lowest threshold upward with Hoeffding-Bentkus p-values; needs no monotone loss"""
    bad = np.flatnonzero(hb_p(L.mean(0), len(L), al) > delta); return (bad[0] - 1) if len(bad) else L.shape[1] - 1
def ltt_rows(L, al, days, cnt, pos, neg, reps=200):
    rng = np.random.default_rng(7); o = dict(naive=[], ltt=[], ltt_mean=[]); d = .1 * al
    for _ in range(reps):
        p = rng.permutation(len(pos)); c, t = p[:len(p) // 2], p[len(p) // 2:]; q = rng.permutation(neg)[len(neg) // 2:]; T = np.r_[pos[t], q]; dy = days[T].sum()
        for r, j in dict(naive=crcB(L[c], al), ltt=ltt(L[c], al, .1), ltt_mean=ltt(L[c], (al - d) / (1 - d), d)).items(): o[r].append((L[t, j].mean(), cnt[T, j].sum() / dy) if j >= 0 else (np.nan, np.nan))
    return {k: np.array(v) for k, v in o.items()}
def testing(coh):
    """added after the results of utility had been seen"""
    rows = []
    for seed in range(5):
        S, off, e, G, _ = C.load(coh, seed, 'gbm'); pos, neg = np.flatnonzero(e - 3 >= 0), np.flatnonzero(e < 0); V = np.tile([value(d) for d in range(13)], (len(e), 1)); days = np.diff(off) / 24
        for k in (3, 6):
            cnt = eval_snooze(S, off, e, G, k, 12, 3)[1]; L = graded(S, off, e, G, k, V)[0][pos]
            for al in (.3, .4, .5): s = ltt_rows(L, al, days, cnt, pos, neg); record(rows, s, cohort=coh, seed=seed, k=k, alpha=al); [r.update(exceed=float(np.nanmean(s[r['rule']][:, 0] > al))) for r in rows[-3:]]
    pd.DataFrame(rows).to_csv(f'{R}/value_testing_{coh}.csv', index=False); print(pd.DataFrame(rows).groupby(['cohort', 'k', 'alpha', 'rule']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
def test():
    g = np.random.default_rng(0); n = 0
    for _ in range(3000):
        T = int(g.integers(3, 14)); s = np.round(g.random(T), 1); e = int(g.integers(0, T)); k = int(g.integers(0, 5)); V = np.round(g.random((1, T)), 1) * (g.random((1, T)) < .7); G = np.r_[-np.inf, np.unique(s)]; L, l0, up = graded(s, np.array([0, T]), np.array([e]), G, k, V); E = envelope(L); assert (l0 <= L + 1e-12).all() and (E <= up + 1e-12).all() and (np.diff(up[0]) >= -1e-12).all(); n += len(G)
        W = np.zeros((1, T)); H = int(g.integers(0, e + 1)); h = int(g.integers(0, H + 1)); W[0, h:H + 1] = 1; L, l0, up = graded(s, np.array([0, T]), np.array([e]), G, k, W); m = eval_snooze(s, np.array([0, T]), np.array([e]), G, k, H, h)[0]; assert (L == m).all(); w = eval_window(s, np.array([0, T]), np.array([e]), G, H, h, k)
        if k < min(H, e) - h + 1: assert (up == w).all()      # the window is a special case
    print('bounds hold at', n, 'thresholds; the window of the main text is the special case')
def splits(LL, days, cnt, pos, neg, al, B, reps=200, ev=None, test_loss='sn'):
    rng = np.random.default_rng(7); o = {}
    for _ in range(reps):
        p = rng.permutation(len(pos)); c, t = p[:len(p) // 2], p[len(p) // 2:]; q = rng.permutation(neg)[len(neg) // 2:]; T = np.r_[pos[t], q]; dy = days[T].sum()
        for r, (cal, lvl) in LL.items():
            j = crcB(cal[c], lvl, B); o.setdefault(r, []).append((LL['naive'][0][t, j].mean(), cnt[T, j].sum() / dy) if j >= 0 else (np.nan, np.nan))
    return {r: np.array(v) for r, v in o.items()}
def record(rows, S_, base='naive', **kw):
    b = S_[base]
    for r, v in S_.items(): ok = ~np.isnan(v[:, 0]) & ~np.isnan(b[:, 0]); rows.append(dict(**kw, rule=r, feasible=(~np.isnan(v[:, 0])).mean(), loss=np.nanmean(v[:, 0]) if ok.any() else np.nan, loss_sd=np.nanstd(v[:, 0]) if ok.any() else np.nan, alarms=np.nanmean(v[:, 1]) if ok.any() else np.nan, extra=100 * (v[ok, 1].mean() / b[ok, 1].mean() - 1) if ok.any() else np.nan))
def utility(coh):
    rows = []
    for seed in range(5):
        S, off, e, G, _ = C.load(coh, seed, 'gbm'); pos, neg = np.flatnonzero(e - 3 >= 0), np.flatnonzero(e < 0); V = np.tile([value(d) for d in range(13)], (len(e), 1)); days = np.diff(off) / 24
        for k in (3, 6):
            cnt = eval_snooze(S, off, e, G, k, 12, 3)[1]; L, l0, up = (x[pos] for x in graded(S, off, e, G, k, V)); E = envelope(L); assert (l0 <= L).all() and (E <= up + 1e-12).all(); nm = float((np.diff(L, axis=1) < -1e-12).any(1).mean())
            for al in (.3, .4, .5): record(rows, splits(dict(naive=(L, al), after=(l0, al), envelope=(E, al), bound=(up, al)), days, cnt, pos, neg, al, 1.), cohort=coh, seed=seed, k=k, alpha=al, nonmon=nm, floor=float(E[:, 0].mean()), n_cal=len(pos) // 2)
    pd.DataFrame(rows).to_csv(f'{R}/value_utility_{coh}.csv', index=False); print(coh, 'done')
def prep(c):
    src = open(os.path.join(H_, 'prep_ioh.py'), encoding='utf-8').read().split('T,off,on,sub=')[0]; sys.argv = ['prep_ioh.py', c]; ns = {'__file__': os.path.join(H_, 'prep_ioh.py')}; exec(compile(src, 'prep_ioh', 'exec'), ns); T, off, on, who, seen, P = [], [0], [], [], set(), 0
    for sid, x, s in ns['cases']:
        if sid in seen: continue
        m = x[:, 0]; ok = m >= 65; run = np.convolve(ok, np.ones(10), 'valid') == 10; valid = np.flatnonzero(m == m); p = 0; F = None; n = 0
        while True:
            a = np.flatnonzero(run[p:])
            if not len(a): break
            a = p + a[0] + 9; lo = np.flatnonzero((m[a:-1] < 65) & (m[a + 1:] < 65)); e = lo[0] if len(lo) else -1; end = a + e + 1 if e >= 0 else valid[-1] + 1
            if end <= a: break
            if e < 0 and n == 0 and end - a < 20: break                          # the rule of the main text for a first segment without an event
            if F is None: F = ns['feats'](ns['ffill'](x, 5)); seen.add(sid)
            f = F[a:end]; T.append(np.concatenate([f, np.repeat(s[None], len(f), 0), np.arange(len(f))[:, None]], 1).astype(np.float32)); off.append(off[-1] + len(f)); on.append(e); who.append(P); n += 1
            if e < 0: break
            p = a + e + 2
            if p >= len(run): break
        P += n > 0
    T, off, on, who = np.concatenate(T), np.array(off), np.array(on), np.array(who); z = np.load(f'{D}/feat_{c}.npz'); first = np.r_[0, np.flatnonzero(np.diff(who)) + 1]; assert P == len(z['on']) and (on[first] == z['on']).all(); np.savez(f'{D}/episodes_{c}.npz', T=T, off=off, on=on, who=who)
    h = C.CFG[c]['h']; w = np.bincount(who[on >= h], minlength=P); print(c, P, 'patients; segments', len(on), 'episodes', int((on >= 0).sum()), 'that can be warned of', int(w.sum()), 'in', int((w > 0).sum()), 'patients; per patient', np.bincount(np.minimum(w[w > 0], 12)).tolist(), 'share after the first', round(1 - (w > 0).sum() / w.sum(), 3))
def score(c, seed):
    f = f'{D}/scores/episodes_{c}_{seed}.npz'
    if os.path.exists(f): z = np.load(f); return z['s'], z['part']
    import lightgbm as lgb; z = np.load(f'{D}/episodes_{c}.npz'); T, off, on, who = (z[k] for k in ('T', 'off', 'on', 'who')); N = who.max() + 1; HZ = 15 if c == 'V' else 12; seg = np.repeat(np.arange(len(on)), np.diff(off)); t = np.arange(len(seg)) - off[seg]; o = on[seg]; y = ((o >= 0) & (t >= o - HZ)).astype(np.float32); q = np.random.default_rng(1000 + seed).permutation(N); part = np.zeros(N, int); part[q[int(.4 * N):int(.5 * N)]] = 1; part[q[int(.5 * N):]] = 2; tr, va, te = (part[who[seg]] == j for j in range(3))
    b = lgb.train(dict(objective='binary', metric='average_precision', learning_rate=.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=6, seed=seed), lgb.Dataset(T[tr], y[tr]), 800, valid_sets=[lgb.Dataset(T[va], y[va])], callbacks=[lgb.early_stopping(60, verbose=False)]); s = b.predict(T); from sklearn.metrics import roc_auc_score; print(c, seed, 'test AUROC', round(roc_auc_score(y[te], s[te]), 3), flush=True); np.savez(f, s=s, part=part); return s, part
def episodes(c):
    cf = C.CFG[c]; H, h, k, step = cf['H'], cf['h'], cf['k'], cf['step_h']; z = np.load(f'{D}/episodes_{c}.npz'); off, on, who = z['off'], z['on'], z['who']; rows = []; MX = 10
    for seed in range(5):
        s, part = score(c, seed); v = np.flatnonzero((part[who] == 1)); Sv, ov = C.take(s, off, v); G = C.make_grid(Sv, ov, on[v], H, h); I = np.flatnonzero(part[who] == 2); S, op = C.take(s, off, I); e = on[I].astype(np.int64); w = np.unique(who[I], return_inverse=True)[1]; n = w.max() + 1; warn = e - h >= 0
        first = np.zeros(len(e), int); q = {}
        for i in range(len(e)):
            if warn[i]: q[w[i]] = q.get(w[i], 0) + 1; first[i] = q[w[i]]
        L, cnt = eval_snooze(S, op, e, G, k, H, h)[:2]; l0, up = eval_window(S, op, e, G, H, h, 0), eval_window(S, op, e, G, H, h, k); add = lambda X, m: np.stack([np.bincount(w[m], X[m, j].astype(float), n) for j in range(X.shape[1])], 1); ne = np.bincount(w[warn], minlength=n); pos, neg = np.flatnonzero(ne > 0), np.flatnonzero(ne == 0); days = np.bincount(w, np.diff(op) * step, n); cn = add(cnt, np.ones(len(e), bool)); cap = warn & (first <= MX); nc = np.minimum(ne, MX)
        share = {a: (add(X, warn)[pos] / ne[pos, None]) for a, X in (('naive', L), ('after', l0), ('envelope', envelope(L)), ('bound', up))}; num = {a: add(X, cap)[pos] for a, X in (('naive', L), ('after', l0), ('envelope', envelope(L)), ('bound', up))}; share['envelope'] = envelope(share['naive']); num['envelope'] = envelope(num['naive']); full = add(L, warn)[pos]
        assert (share['envelope'] <= share['bound'] + 1e-12).all() and (num['envelope'] <= num['bound'] + 1e-12).all()
        for al in (.05, .1, .2):
            meta = dict(cohort=c, seed=seed, k=k, alpha=al, patients=len(pos), episodes=int(ne.sum()), capped=int((ne - nc).sum())); record(rows, splits({a: (x, al) for a, x in share.items()}, days, cn, pos, neg, al, 1.), target='patient', **meta)
            # ratio: E[missed - al * episodes] <= 0, loss bounded by (1 - al) MX
            rng = np.random.default_rng(7); o = {}
            for _ in range(200):
                p = rng.permutation(len(pos)); cc, t = p[:len(p) // 2], p[len(p) // 2:]; qn = rng.permutation(neg)[len(neg) // 2:]; T = np.r_[pos[t], qn]
                for a, x in num.items():
                    r = ((x[cc] - al * nc[pos[cc], None]).sum(0) + (1 - al) * MX) / (len(cc) + 1); ok = np.flatnonzero(r <= 1e-12); j = ok[-1] if len(ok) else -1; o.setdefault(a, []).append((num['naive'][t, j].sum() / nc[pos[t]].sum(), cn[T, j].sum() / days[T].sum()) if j >= 0 else (np.nan, np.nan))
            record(rows, {a: np.array(v) for a, v in o.items()}, target='episode', **meta)
    pd.DataFrame(rows).to_csv(f'{R}/value_episodes_{c}.csv', index=False); print(c, 'done')
def spread(c):
    cf = C.CFG[c]; H, h, k = cf['H'], cf['h'], cf['k']; rows = []
    for seed in range(5):
        S, off, e, G, _ = C.load(c, seed, 'gbm', H=H, h=h); pos, neg = np.flatnonzero(e - h >= 0), np.flatnonzero(e < 0); L, cnt = eval_snooze(S, off, e, G, k, H, h)[:2]; LL = dict(naive=L[pos], after=eval_window(S, off, e, G, H, h, 0)[pos], envelope=envelope(L[pos]), bound=eval_window(S, off, e, G, H, h, k)[pos]); days = np.diff(off) * cf['step_h'] / (24 if c in 'AB' else 1); s = splits({a: (x.astype(float), .1) for a, x in LL.items()}, days, cnt, pos, neg, .1, 1.)
        for r, v in s.items(): q = 100 * (v[:, 1] / s['naive'][:, 1] - 1); rows.append(dict(cohort=c, seed=seed, rule=r, miss=v[:, 0].mean(), miss_sd=v[:, 0].std(), alarms=v[:, 1].mean(), alarms_sd=v[:, 1].std(), extra=100 * (v[:, 1].mean() / s['naive'][:, 1].mean() - 1), extra_sd=q.std(), same=float((v[:, 1] == s['naive'][:, 1]).mean())))
    pd.DataFrame(rows).to_csv(f'{R}/value_spread_{c}.csv', index=False); print(c, 'done')
def summ():
    r = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(f'{R}/value_{p}_*.csv')))); pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500); u = r('utility'); print(u.groupby(['cohort', 'k', 'alpha', 'rule']).mean(numeric_only=True).drop(columns='seed').round(4).to_string()); e = r('episodes'); print(e.groupby(['target', 'cohort', 'alpha', 'rule']).mean(numeric_only=True).drop(columns='seed').round(4).to_string()); s = r('spread'); g = s.groupby(['cohort', 'rule']); print(g.mean(numeric_only=True).drop(columns='seed').round(4).to_string()); print(g.extra.agg(['min', 'max']).round(2).to_string()); print(g.miss.agg(['min', 'max']).round(4).to_string())
if __name__ == '__main__': a = sys.argv[1:]; dict(test=test, utility=utility, prep=prep, episodes=episodes, spread=spread, testing=testing, sum=summ)[a[0]](*a[1:])
