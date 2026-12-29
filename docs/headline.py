"""Price of the certificate: additional alarms over calibration without a certificate (Table 2). usage: python docs/headline.py"""
import os, re, json, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TH = dict(light=dict(bg='#ffffff', ink='#191919', sec='#666666', grid='#e7e7e7', blue='#3965bb', orange='#e0813c', aqua='#2fa08c'), dark=dict(bg='#0d1117', ink='#efefef', sec='#9c9c9c', grid='#303030', blue='#5b86dc', orange='#d9793a', aqua='#2fa08c'))
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'], 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True})
def num(s): return float(re.sub(r'\\$|\\^.*|\\\\%|,', '', s.replace('$-$', '-')).strip())
def table(name): return [[c.strip() for c in l.split('&')] for l in open(os.path.join(H, 'tables', name + '.tex'), encoding='utf8').read().replace('\\midrule', '').replace('\\\\', '\n').split('\n') if '&' in l]
def axes(a, t, axis='x'):
    a.tick_params(length=0, colors=t['sec']); a.grid(axis=axis, color=t['grid'], lw=.8); a.spines['bottom'].set_color(t['grid']); a.set_facecolor('none')
def legend(f, t, items, x, y):
    f.legend(handles=[plt.Line2D([], [], marker=m, color=t[c] if m == 'none' else 'none', lw=2, ls=ls, markerfacecolor=t[c], markeredgecolor='none', markersize=9, label=l) for l, c, m, ls in items], loc='upper left', bbox_to_anchor=(x, y), ncol=len(items), frameon=False, labelcolor=t['ink'], handletextpad=.4, columnspacing=1.8, borderaxespad=0, borderpad=0, handlelength=1.4)
def title(f, t, s, sub): f.text(.012, .985, s, ha='left', va='top', fontsize=14.5, fontweight='bold', color=t['ink']); f.text(.012, .9, sub, ha='left', va='top', fontsize=11, color=t['sec'])
def dot(a, t, x, y, c, s=95): a.scatter(x, y, s=s, color=t[c], edgecolor=t['bg'], lw=1.6, zorder=4, clip_on=False)
B = table('main'); g = lambda s: [num(next(r for r in B if r[0].startswith(s))[c]) for c in (4, 7, 10, 13)]; OUR, LTT = g('CRC on the envelope'), g('LTT, converted'); X = ['Sepsis, hospital A', 'Sepsis, hospital B', 'Hypotension, surgery', 'Hypotension, ICU']
def draw(t):
    f, a = plt.subplots(figsize=(9.6, 3.9)); f.subplots_adjust(left=.19, right=.95, top=.7, bottom=.12); axes(a, t); title(f, t, 'The same guarantee for 0.4 to 2.1% more alarms', 'Additional alarms over calibration without a certificate (%), target: at most 10% of the events missed')
    for i, (o, l) in enumerate(zip(OUR, LTT)):
        for v, c, y in ((o, 'blue', .18), (l, 'orange', -.18)): a.barh(-i + y, v, height=.3, color=t[c], zorder=3); a.text(v + 1.8, -i + y, f'{v:+.1f}', va='center', color=t['ink'], fontsize=10)
    a.set_yticks([-i for i in range(4)], X, color=t['ink']); a.set_ylim(-3.55, .55); a.set_xlim(0, 160); a.set_xticks([0, 50, 100, 150])
    legend(f, t, [('monotone envelope (this work)', 'blue', 's', ''), ('Learn-then-Test, same guarantee', 'orange', 's', '')], .012, .82); return f
for mode, t in TH.items(): f = draw(t); f.savefig(os.path.join(H, 'docs', f'headline-{mode}.png'), dpi=190, transparent=True); plt.close(f)
