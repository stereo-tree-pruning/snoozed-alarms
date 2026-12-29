"""results/online.csv -> tables/online.tex (after the change), tables/online_all.tex (all rules), results/numbers_online.json; results/online_curve.csv -> figures/figS1_online"""
import os, json, pandas as pd; from figures import *
P = os.path.join(H, '..', 'tables'); d = rd('online.csv'); K = {'AB': r'hospital A $\to$ B', 'BA': r'hospital B $\to$ A', 'A_MS': r'medical $\to$ surgical', 'A_SM': r'surgical $\to$ medical'}; m = d.groupby(['k', 'stream', 'rule']).mean(); e = d[d.k == 6]
L = []
for s, n in K.items():
    c = [m.loc[6, s, r] for r in ('fixed', 'window', 'online 0.02')]; L.append(f"{n} & {c[0].events2:,.0f} & " + ' & '.join(f'{x.miss2:.3f} & {x.alarms2:.2f}' for x in c) + r' \\')
open(os.path.join(P, 'online.tex'), 'w', newline='\n').write('\\begin{tabular}{lrrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{fixed} & \\multicolumn{2}{c}{last 100} & \\multicolumn{2}{c}{online} \\\\\nstream & events & miss & alarms & miss & alarms & miss & alarms \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}')
L = []
for k in (6, 12):
    L.append((r'\midrule' + '\n' if L else '') + r'\multicolumn{9}{l}{silence of %d hours} \\' % k)
    for s, n in K.items():
        for i, r in enumerate(('fixed', 'window', 'online 0.01', 'online 0.02', 'online 0.05') if k == 6 else ('fixed', 'online 0.02')):
            x = m.loc[k, s, r]; f = lambda v: '--' if v != v else f'{v:.3f}'; L.append(f"{n if i == 0 else ''} & " + {'fixed': 'fixed', 'window': 'last 100'}.get(r, r'online, $\eta=%s$' % r.split()[-1]) + f" & {f(x.miss1)} & {f(x.miss2)} & {f(x.miss2_first100)} & {f(x.miss_all)} & {f(x.bound) if k == 6 else '--'} & {x.alarms1:.2f} & {x.alarms2:.2f} " + r'\\')
open(os.path.join(P, 'online_all.tex'), 'w', newline='\n').write('\\begin{tabular}{llrrrrrrr}\n\\toprule\n & & \\multicolumn{5}{c}{miss rate} & \\multicolumn{2}{c}{alarms} \\\\\nstream & rule & before & after & first 100 & all & bound & before & after \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}')
s = e.groupby(['stream', 'rule', 'seed'])[['miss2', 'alarms2']].mean().groupby(level=[0, 1]).agg(['min', 'max']); json.dump({f'{a} {b}': dict(m.loc[6, a, b].round(4).dropna().to_dict(), seeds=[round(float(v), 3) for v in s.loc[a, b]]) for a in K for b in ('fixed', 'window', 'online 0.01', 'online 0.02', 'online 0.05')} | dict(above_bound=int((e.miss_all > e.bound + 1e-12).sum()), streams=int(e.bound.notna().sum())), open(os.path.join(R, 'numbers_online.json'), 'w'), indent=1)
c = rd('online_curve.csv'); c = c[c.k == 6]; f, ax = plt.subplots(1, 2, figsize=(FULL, 1.9), sharey=True, gridspec_kw=dict(wspace=.06, left=.055, right=.995, bottom=.17, top=.91))
for a, le, (s, t) in zip(ax, 'ab', (('AB', 'Hospital A, then hospital B'), ('BA', 'Hospital B, then hospital A'))):
    for r, col, n, mk in (('fixed', 'orange', 'fixed threshold', 'o'), ('window', 'aqua', 'last 100 events', '^'), ('online 0.02', 'blue', r'online, $\eta=0.02$', 's')):
        q = c[(c.stream == s) & (c.rule == r)].groupby('block').miss.mean(); q = q[q.index >= -3]; q = q[q.index < 17]; x = q.index.to_numpy() * 50 + 25; a.plot(x, q.values, '-', color=C[col], marker=mk, ms=3.8, label=n, **DOT)
    a.axvline(0, color=INK, lw=.7, zorder=0); a.axhline(.1, color=INK, lw=.6, ls=(0, (4, 2)), zorder=0); panel(a, le, t, -.36 if le == 'a' else 0); a.set_xlabel('event patients since the change'); a.set_ylim(0, .27)
ax[0].set_ylabel('timely-miss rate'); ax[1].legend(loc='upper right', handletextpad=.4); save(f, 'figS1_online')
