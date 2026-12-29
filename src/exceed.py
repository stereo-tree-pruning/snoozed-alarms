"""In which of the settings already run does a calibration rule miss more than its target on average? One setting = cohort, risk model, window, silence 0 < k < W, target, and (ncal files) number of calibration events.
A setting is counted only if the rule returned a threshold in every split. Input: main_*, sweep_*, excess_*, ncal_* in results; output: results/numbers_exceed.json. 'union': main and sweep runs together with the runs of exp_excess.py; a setting that both contain counts once, with the main value"""
import glob, json, os, pandas as pd
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); rd = lambda p: pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, p))])
A = pd.concat([rd('main_*.csv'), rd('sweep_*.csv')]); A = A.drop_duplicates(['cohort', 'seed', 'model', 'H', 'h', 'k', 'alpha', 'rule']); A = A[(A.k > 0) & (A.k < A.H - A.h + 1)]; N = rd('ncal_*_01234_gbm.csv'); out = {}
for nm, D, key in (('settings', A, ['cohort', 'model', 'H', 'h', 'k', 'alpha']), ('few_events', N, ['cohort', 'model', 'alpha', 'n'])):
    for r in ('stateless_then_snooze', 'naive_crc', 'crc_c_stability', 'envelope_crc', 'window_crc', 'ltt_bonferroni'):
        g = D[(D.rule == r)].groupby(key).agg(miss=('miss', 'mean'), feas=('feasible', 'min')).reset_index(); g = g[g.feas >= .999]
        if len(g): g['ratio'] = g.miss / g.alpha; t = g.sort_values('ratio').iloc[-1]; out[f'{nm}|{r}'] = dict(settings=len(g), above=int((g.miss > g.alpha).sum()), max_ratio=round(float(g.ratio.max()), 3), mean_ratio=round(float(g.ratio.mean()), 3), worst={c: (t[c] if isinstance(t[c], str) else float(t[c])) for c in key}); print(nm, r, out[f'{nm}|{r}'])
K = ['cohort', 'model', 'H', 'h', 'k', 'alpha']; X = rd('excess_*.csv'); X['H'] = X.cohort.map(dict(A=12, B=12, V=15, E=12)); X['h'] = X.cohort.map(dict(A=3, B=3, V=2, E=1))
for r, c in (('stateless_then_snooze', 'after'), ('naive_crc', 'naive')):
    a, b = A[A.rule == r].groupby(K).miss.mean(), X.groupby(K)[c].mean(); j = pd.concat([a, b], axis=1); w = j.miss.fillna(j[c]); q = w / w.index.get_level_values('alpha'); v = j[c].fillna(j.miss) / w.index.get_level_values('alpha')
    out[f'union|{r}'] = dict(settings=len(w), above=int((q > 1).sum()), above_with_other_value=int((v > 1).sum()), max_ratio=round(float(q.max()), 3), overlap=int(j.notna().all(axis=1).sum()), max_difference=round(float((j.miss - j[c]).abs().max()), 4), worst=dict(zip(K, map(str, q.idxmax())))); print('union', r, out[f'union|{r}'])
json.dump(out, open(os.path.join(H, 'numbers_exceed.json'), 'w'), indent=1)
