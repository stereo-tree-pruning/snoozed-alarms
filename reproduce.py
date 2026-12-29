"""Rebuilds the tables and figures from the stored results and compares every table and number with the shipped version.
usage: python reproduce.py [--list]"""
import os, sys, time, json, math, subprocess, glob
H = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ('tables.py', {}, 'main tables'),
    ('table_stress.py', {}, 'stress test'),
    ('table_excess.py', {}, 'excess without a certificate'),
    ('table_online.py', {}, 'online rule, Figure S1'),
    ('figures.py', {}, 'Figures 1, 3, 4 and 5'),
    ('table_value.py', {}, 'graded values, all episodes, variation'),
    ('style_tables.py', {}, 'row colours and best values')
]
def state():
    F = sorted(glob.glob(os.path.join(H, 'tables*', '*.tex')) + glob.glob(os.path.join(H, 'results', 'numbers*.json')))
    return {os.path.relpath(f, H).replace('\\', '/'): (os.stat(f).st_mtime_ns, open(f, encoding='utf8').read().replace('\r\n', '\n')) for f in F}
def same(a, b):                                                          # text must be equal, numbers in JSON files up to rounding in the last digits
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    return a == b or isinstance(a, (int, float)) and isinstance(b, (int, float)) and (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or a != a and b != b)
def equal(f, a, b): return a == b or f.endswith('.json') and same(json.loads(a), json.loads(b))
if '--list' in sys.argv: [print(f"{(' '.join(f'{k}={v}' for k, v in e.items()) + ' ' if e else '')}python src/{c}  # {what}") for c, e, what in STEPS]; sys.exit()
old, bad, t0 = state(), [], time.time()
for c, e, what in STEPS:
    t = time.time(); p = subprocess.run([sys.executable, *('src/' + c).split()], cwd=H, env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1', **e}, capture_output=True, text=True, encoding='utf8', errors='replace')
    print(f"{'ok    ' if p.returncode == 0 else 'FAILED'} {time.time() - t:6.1f} s  {what}", flush=True)
    if p.returncode: bad.append(c); print(p.stderr[-1500:])
new = state(); done = [f for f in new if f not in old or new[f][0] != old[f][0]]; diff = [f for f in done if f not in old or not equal(f, old[f][1], new[f][1])]
print(f'\n{len(done)} tables and number files rebuilt, {len(done) - len(diff)} equal to the shipped version, {time.time() - t0:.0f} s'); [print('  changed:', f) for f in diff]; sys.exit(bool(bad or diff))
