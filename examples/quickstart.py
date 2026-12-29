"""Calibrate a snoozed alarm on synthetic risk scores: at most 10% of the events may be missed, and after an alarm the system is silent for six steps."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from core import eval_snooze, envelope, crc

k, H, h, target = 6, 12, 1, .1                          # silence, useful window from 12 to 1 steps before the event, allowed miss rate
def stays(n, g):
    """n event stays: autocorrelated noise, sometimes an early peak just before the window, a stronger one in the window"""
    S, off, onset = [], [0], []
    for _ in range(n):
        T = int(g.integers(24, 72)); e = T - 1; s = np.zeros(T); s[0] = .5 * g.normal()
        for t in range(1, T): s[t] = .8 * s[t - 1] + .3 * g.normal()
        s[e - 13] += 2 * (g.random() < .5); s[e - 9] += 4 * g.random() ** .3
        S.append(s); off.append(off[-1] + T); onset.append(e)
    return np.concatenate(S), np.array(off), np.array(onset)

g = np.random.default_rng(0); grid = np.linspace(-3, 5, 161); rows = []
S, off, e = stays(20000, g); test, test_alarms = eval_snooze(S, off, e, grid, k, H, h)[:2]
for _ in range(200):
    S, off, e = stays(200, g); loss = eval_snooze(S, off, e, grid, k, H, h)[0].astype(float)
    a, b = crc(loss, target), crc(envelope(loss), target)                      # without and with the envelope
    rows.append([test[:, a].mean(), test_alarms[:, a].mean(), test[:, b].mean(), test_alarms[:, b].mean()] if b >= 0 else [np.nan] * 4)
m = np.nanmean(rows, 0)
print('threshold ' + ''.join(f'{grid[j]:7.2f}' for j in range(40, 141, 20)) + '\nmiss rate ' + ''.join(f'{test[:, j].mean():7.3f}' for j in range(40, 141, 20)) + '   <- not monotone\n')
print(f'calibration on the snoozed loss  miss {m[0]:.3f}  alarms per stay {m[1]:.2f}  (no guarantee)')
print(f'calibration on its envelope      miss {m[2]:.3f}  alarms per stay {m[3]:.2f}  (mean miss rate at most {target})')
