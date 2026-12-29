"""Table of Proposition 6: results/excess_*.csv -> tables/excess.tex"""
import glob, os, pandas as pd; H = os.path.dirname(os.path.abspath(__file__)); d = pd.concat(map(pd.read_csv, glob.glob(os.path.join(H, '..', 'results', 'excess_*.csv')))); g = d.groupby(['cohort', 'model', 'k', 'alpha']).mean(numeric_only=True)
N = dict(A='sepsis, hospital A', B='sepsis, hospital B', V='hypotension, surgery', E='hypotension, ICU'); M = dict(gbm='gradient boosting', news='early-warning score', text='text model', map='pressure rule'); L = []
for c, ks in (('A', (6, 9)), ('B', (6, 9)), ('V', (10, 13)), ('E', (6, 11))):
    for i, m in enumerate([m for m in M if (c, m) in g.index.droplevel([2, 3])]):
        r = [N[c] if i == 0 else '', M[m]]
        for k in ks: q = g.loc[(c, m, k, .1)]; r += [str(k), f'{q.delta_env:.3f}', f'{q.delta:.3f}', f'{q.naive:.3f}', f'{q.after:.3f}']
        L.append(' & '.join(r) + r'\\')
    L[-1] += r'[2pt]' if c != 'E' else ''
h = r'$k$ & \multicolumn{2}{c}{largest excess} & CRC & after'
open(os.path.join(H, '..', 'tables', 'excess.tex'), 'w', newline='\n').write('\\begin{tabular}{@{}llrrrrrrrrrr@{}}\n\\toprule\ncohort & model & ' + h + ' & ' + h + '\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
