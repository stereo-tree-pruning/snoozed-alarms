"""Tables of exp_value.py: graded values (utility), all episodes of a patient (episodes), variation of the main table (spread). Writes tables_color/{utility,episodes,spread}.tex"""
import os, re, glob, json, pandas as pd
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(H, 'results'); OUT = os.path.join(H, 'tables_color')
def zebra(rows, color=lambda r: None):
    """grey and white rows in turn, one colour for the main result"""
    out = []
    for z, r in enumerate(rows): c = color(r) or ('tabzebra' if z % 2 else None); out.append((r'\rowcolor{%s}' % c if c else '') + r + r'\\')
    return '\n'.join(out)
def put(name, tex): open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf8', newline='\n').write(tex); print(name)
r = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, f'value_{p}_?.csv')))]); NM = dict(A='sepsis, hospital A', B='sepsis, hospital B', V='surgery', E='ICU'); d3 = lambda v: f'{v:.3f}'.lstrip('0') if v < 1 else f'{v:.3f}'; pc = lambda v: f'{v:+.1f}'.replace('-', '$-$').replace('+', '') if v < -.05 else f'{v:.1f}'
u = r('utility').groupby(['cohort', 'k', 'alpha', 'rule']).mean(numeric_only=True); t = r('testing').groupby(['cohort', 'k', 'alpha', 'rule']).mean(numeric_only=True); L = []; N = {}
for c in 'AB':
    rows = []
    for k in (3, 6):
        for a in (.3, .4, .5):
            x = u.loc[c, k, a]; y = t.loc[c, k, a]; assert abs(x.loss['naive'] - y.loss['naive']) < 1e-9; f = y.feasible['ltt']; sup = '' if f > .9995 else r'$^{' + (f'{100 * f:.1f}' if f > .99 else f'{100 * f:.0f}') + r'}$'; e, l = x.extra['envelope'], y.extra['ltt']; b = lambda v, w: r'\best{%.1f}' % v if v <= w else f'{v:.1f}'; ok = f > .9995
            rows.append(' & '.join([(NM[c] if (k, a) == (3, .3) else ''), str(k) if a == .3 else '', f'{a:g}'.lstrip('0'), f'{100 * x.nonmon["naive"]:.0f}', d3(x.loss['naive']), d3(x.loss['after']), d3(x.loss['envelope']), d3(y.loss['ltt']) + sup, f"{x.alarms['naive']:.2f}", b(e, l if ok else 1e9), b(l, e) if ok else f'{l:.1f}']))
    L += [zebra(rows)] + ([r'\midrule'] if c == 'A' else [])
put('utility', '{\\tabstyle\n\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n\\rowcolor{tabhead}& & & non-mon. & \\multicolumn{4}{c}{mean loss} & alarms & \\multicolumn{2}{c@{}}{additional alarms (\\%)}\\\\\n\\cmidrule(lr){5-8}\\cmidrule(l){10-11}\n\\rowcolor{tabhead}cohort & $k$ & $\\alpha$ & (\\%) & CRC & after & envelope & testing & CRC & envelope & testing\\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}}%\n')
e = r('episodes').groupby(['target', 'cohort', 'alpha', 'rule']).mean(numeric_only=True); L = []
for i, (tg, nm) in enumerate((('patient', 'share missed per patient, mean'), ('episode', 'share of all episodes missed'))):
    rows = []
    for c in 'VE':
        for a in (.05, .1, .2):
            x = e.loc[tg, c, a]; f = x.feasible['naive']; assert x.feasible.nunique() == 1; sup = '' if f > .9995 else r'$^{%.0f}$' % (100 * f); rows.append(' & '.join([NM[c] if a == .05 else '', f'{a:g}'.lstrip('0'), d3(x.loss['naive']) + sup, d3(x.loss['after']), d3(x.loss['envelope']), d3(x.loss['bound']), f"{x.alarms['naive']:.2f}", pc(x.extra['after']), pc(x.extra['envelope']), pc(x.extra['bound'])]))
    L += [r'\rowcolor{tabref}\multicolumn{10}{@{}l@{}}{\emph{Controlled: ' + nm + r'}}\\', zebra(rows)] + ([r'\midrule'] if not i else [])
put('episodes', '{\\tabstyle\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n\\rowcolor{tabhead}& & \\multicolumn{4}{c}{missed} & alarms & \\multicolumn{3}{c@{}}{additional alarms (\\%)}\\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){8-10}\n\\rowcolor{tabhead}cohort & $\\alpha$ & CRC & after & envelope & window & CRC & after & envelope & window\\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}}%\n')
s = r('spread'); L = []; RN = dict(naive='CRC on the snoozed loss', after='calibrate, then snooze', envelope='envelope certificate', bound='shortened window')
for i, c in enumerate('ABVE'):
    rows = []
    for q in ('naive', 'after', 'envelope', 'bound'): x = s[(s.cohort == c) & (s.rule == q)]; rows.append(' & '.join([dict(A='sepsis, hospital A', B='sepsis, hospital B', V='hypotension, surgery', E='hypotension, ICU')[c] if q == 'naive' else '', RN[q], d3(x.miss.mean()), d3(x.miss_sd.mean()), f'{d3(x.miss.min())}--{d3(x.miss.max())}', f'{x.alarms.mean():.2f}', f'{x.alarms_sd.mean():.2f}'] + (['--', '--', '--'] if q == 'naive' else [pc(x.extra.mean()), f'{x.extra_sd.mean():.1f}', f'{pc(x.extra.min())} to {pc(x.extra.max())}'])))
    L += [zebra(rows, lambda r: 'tabours' if 'envelope' in r else None)] + ([r'\midrule'] if i < 3 else [])
put('spread', '{\\tabstyle\n\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\n\\rowcolor{tabhead}& & \\multicolumn{3}{c}{miss rate} & \\multicolumn{2}{c}{alarms} & \\multicolumn{3}{c@{}}{additional alarms (\\%)}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-10}\n\\rowcolor{tabhead}cohort & rule & mean & s.d. & seeds & mean & s.d. & mean & s.d. & seeds\\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}}%\n')
