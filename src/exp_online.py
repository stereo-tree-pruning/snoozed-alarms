"""Certificates without exchangeability: the threshold is adjusted after every event stay. Level l in (-inf, 1]; threshold = grid point of rank ceil(l * M) from below, and the lowest one (-inf: alarm whenever the silence allows) if l <= 0.
After an event stay with loss L (snoozed rule at the threshold in use): l <- min(1, l + eta * (alpha - L)). If k < W the loss at -inf is 0, so l never falls below -eta (1 - alpha) and for every sequence of T event stays the mean loss is at most alpha + (l_1 / eta + 1 - alpha) / T.
Streams (gradient boosting, k = 6, alpha = .1): the model of one hospital on its own stays and then on those of the other; within hospital A medical and then surgical ICU stays, and the reverse. The start level is the envelope certificate from half of the first part, which does not enter the stream.
Rules: fixed (start threshold kept), online with eta .01, .02 and .05, window (envelope certificate from the last 100 event stays). Event-free stays are spread evenly over the stream and only counted for the alarms.
usage: exp_online.py run | bound    (bound: random and adversarial loss sequences)"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from core import *; import cohort as C
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); AL = .1; H, h, W = 12, 3, 10; ETA = (.01, .02, .05); REPS = 20; WIN = 100
def ix(l, M): return 0 if l <= 0 else min(M, int(np.ceil(l * M))) - 1
def online(L, l, eta, al=AL):
    """L: event stays in order x thresholds; returns the threshold used for every stay and the levels"""
    M = L.shape[1]; J = np.empty(len(L), int); V = np.empty(len(L) + 1); V[0] = l
    for t in range(len(L)): J[t] = ix(V[t], M); V[t + 1] = min(1., V[t] + eta * (al - L[t, J[t]]))
    return J, V
def windowed(E, first, n):
    """E: envelopes of the stream; first: envelopes known before it starts"""
    A = np.concatenate([first, E]); m = len(first); return np.array([max(0, crc(A[max(0, m + t - n):m + t], AL)) for t in range(len(E))])
def parts(name, seed, k):
    """two lists (losses, envelopes, alarm counts of all stays, days, event index) for the first and the second part of the stream, on the grid of the model"""
    src = name[0]; cf = C.CFG[src]; out = []
    if name in ('AB', 'BA'): D = [C.load(src, seed, 'gbm'), C.load(src, seed, 'gbm', name[1])]; G = D[0][3]; sel = [None, None]
    else: D = [C.load('A', seed, 'gbm')] * 2; G = D[0][3]; f = C.feat('A'); V = f['V'][f['off'][D[0][4]]]; u = [V[:, 36] == 1, V[:, 37] == 1]; sel = u if name == 'A_MS' else u[::-1]
    for (S, off, e, _, _), s in zip(D, sel):
        I = np.arange(len(e)) if s is None else np.flatnonzero(s); Sp, op = C.take(S, off, I); ee = e[I]; m, c, _, _ = eval_snooze(Sp, op, ee, G, k, H, h); pos = np.flatnonzero(ee - h >= 0); neg = np.flatnonzero(ee < 0); out.append((m[pos], envelope(m[pos]), c, np.diff(op) / 24, pos, neg))
    return out
def run():
    rows, curve = [], []
    for k in (6, 12):
        for name in ('AB', 'BA', 'A_MS', 'A_SM'):
            for seed in range(5):
                P = parts(name, seed, k)
                for r in range(REPS):
                    g = np.random.default_rng([seed, r]); p = g.permutation(len(P[0][4])); cal, a = p[:len(p) // 2], p[len(p) // 2:]; b = g.permutation(len(P[1][4])); L = np.concatenate([P[0][0][a], P[1][0][b]]); E = np.concatenate([P[0][1][a], P[1][1][b]]); n1 = len(a); M = L.shape[1]; j0 = crc(P[0][1][cal], AL); l0 = (max(j0, 0) + .5) / M
                    J = dict(fixed=np.full(len(L), max(j0, 0)), window=windowed(E, P[0][1][cal], WIN)); bd = {}
                    for eta in ETA: J[f'online {eta}'], V = online(L, l0, eta); bd[f'online {eta}'] = AL + (l0 / eta + 1 - AL) / len(L); assert k >= W or V.min() >= -eta * (1 - AL) - 1e-12
                    q = [g.permutation(P[0][5])[:len(P[0][5]) // 2], g.permutation(P[1][5])]      # event-free stays of each part, evenly spread over the event stays
                    for nm, j in J.items():
                        x = L[np.arange(len(L)), j].astype(float); al = []
                        for s, (lo, hi) in enumerate(((0, n1), (n1, len(L)))):
                            ev = P[s][4][a if s == 0 else b]; jn = j[lo + (np.arange(len(q[s])) * (hi - lo) // len(q[s]))]; al.append((P[s][2][ev, j[lo:hi]].sum() + P[s][2][q[s], jn].sum()) / (P[s][3][ev].sum() + P[s][3][q[s]].sum()))
                        assert nm not in bd or k >= W or x.mean() <= bd[nm] + 1e-12
                        y = x[n1:]; rows.append(dict(k=k, stream=name, seed=seed, rep=r, rule=nm, events1=n1, events2=len(y), miss1=x[:n1].mean(), miss2=y.mean(), miss2_first100=y[:100].mean(), miss2_rest=y[100:].mean() if len(y) > 150 else np.nan, miss_all=x.mean(), bound=bd.get(nm, np.nan), alarms1=al[0], alarms2=al[1]))
                        w = np.concatenate([x[max(0, n1 - 200):n1][::-1], []]); curve += [dict(k=k, stream=name, rule=nm, seed=seed, block=-1 - i // 50, miss=v) for i, v in enumerate(w)] + [dict(k=k, stream=name, rule=nm, seed=seed, block=i // 50, miss=v) for i, v in enumerate(y[:len(y) // 50 * 50])] if r < 20 else []
    d = pd.DataFrame(rows); d.to_csv(os.path.join(R, 'online.csv'), index=False); pd.DataFrame(curve).groupby(['k', 'stream', 'rule', 'block', 'seed']).miss.mean().reset_index().to_csv(os.path.join(R, 'online_curve.csv'), index=False)
    t = d.groupby(['k', 'stream', 'rule'])[['events1', 'events2', 'miss1', 'miss2', 'miss2_first100', 'miss2_rest', 'miss_all', 'bound', 'alarms1', 'alarms2']].mean(); print(t.round(4).to_string())
def bound():
    """the bound on loss tables with loss 0 at the lowest threshold: random tables, and an adversary that misses whenever it can"""
    g = np.random.default_rng(0); worst = -1; n = 0
    for _ in range(20000):
        T, M = int(g.integers(5, 400)), int(g.integers(2, 60)); al, eta, l = g.uniform(.01, .5), 10 ** g.uniform(-3, 0), g.uniform(0, 1); L = np.ones((T, M)) if g.random() < .5 else (g.random((T, M)) < g.random()).astype(float); L[:, 0] = 0; J, V = online(L, l, eta, al); m = L[np.arange(T), J].mean(); b = al + (l / eta + 1 - al) / T; worst = max(worst, m - b); n += 1
    print(n, 'sequences, largest mean loss minus bound', worst)
if __name__ == '__main__': bound() if sys.argv[1] == 'bound' else run()
