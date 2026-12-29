"""Drawing helpers for the flow diagrams, in inches. Every connector, box, icon and text is registered, and check() reports any connector that
crosses or touches another one, runs through a box, an icon or a text it does not end at, and any two texts, or text and icon, that overlap.
Icons: Icons8 (https://icons8.com), free licence, PNG 100 px, unchanged; the README shows the credit link, the files
are not part of this repository, where icons are left blank."""
from style import os, np, plt, H, INK, SEC, LINE, PALE, EDGE, TINT
from matplotlib.patches import Rectangle, Polygon
IC = os.path.join(H, '..', 'figures', 'icons')
plt.rcParams['image.composite_image'] = False   # with interpolation='none' the PDF holds each icon with all its pixels; otherwise they are merged into one image of 100 dpi
class Flow:
    def __init__(s, w, h, f=None, at=(0, 0)):
        """a new figure of w x h inches, or a panel of this size in the figure f with its lower left corner at `at`"""
        s.f = f or plt.figure(figsize=(w, h)); W, V = s.f.get_size_inches(); s.a = s.f.add_axes([at[0] / W, at[1] / V, w / W, h / V]); s.w, s.h = w, h; s.a.set_xlim(0, w); s.a.set_ylim(0, h); s.a.axis('off'); s.T, s.B, s.L, s.I = [], [], [], []
    def text(s, x, y, t, fs=7, c=INK, ha='center', va='center', check=True, **k):
        o = s.a.text(x, y, t, fontsize=fs, color=c, ha=ha, va=va, zorder=8, linespacing=1.25, **k); check and s.T.append(o); return o
    def box(s, x, y, w, h, fc='white', ec=LINE, lw=.7, z=2, solid=True, ls='-'):
        s.a.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)); solid and s.B.append((x, y, x + w, y + h))
    def head(s, x, w, letter, title, sub='', h=.19, fc=TINT['grey'], ic=None):
        """title strip of a panel, from x to x + w at the top of the figure: bold letter, bold title, optional remark"""
        y = s.h - h; s.a.add_patch(Rectangle((x, y), w, h, fc=fc, ec='none', zorder=0)); b = y + h / 2 - .036; s.text(x + .07, b, letter, 8.4, ha='left', va='baseline', weight='bold'); o = s.text(x + .22, b, title, 7.2, ha='left', va='baseline', weight='bold')
        if sub: s.f.canvas.draw(); s.text(s.a.transData.inverted().transform(o.get_window_extent())[1, 0] + .09, b, sub, 6.2, SEC, 'left', 'baseline')
        ic and s.icon(ic, x + w - .13, y + h / 2, .16)
    def dot(s, x, y, c, ms=4.8, hollow=False): s.a.plot(x, y, 'o', ms=ms, mfc='white' if hollow else c, mec=EDGE, mew=.45, zorder=5)
    def area(s, x, y, w, h, fc=PALE, z=0): s.a.add_patch(Rectangle((x, y), w, h, fc=fc, ec='none', zorder=z))
    def diamond(s, x, y, w, h, fc='white', ec=LINE, lw=.7): s.a.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True, fc=fc, ec=ec, lw=lw, zorder=2)); s.B.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, 'd'))
    def icon(s, n, x, y, d=.26):
        F = os.path.join(IC, n + '.png'); s.a.imshow(plt.imread(F) if os.path.exists(F) else np.ones((2, 2, 3)), extent=(x - d / 2, x + d / 2, y - d / 2, y + d / 2), zorder=6, interpolation='none', aspect='auto'); s.a.set_xlim(0, s.w); s.a.set_ylim(0, s.h); s.I.append((x - d / 2, y - d / 2, x + d / 2, y + d / 2))
    def line(s, *p, c=LINE, lw=.9, head=True, ls='-', z=3, tee=False):
        """polyline through the points p with an arrow head at the end; tee=True lets it start on another connector"""
        p = np.array(p, float); s.L.append((p, tee)); q = p.copy()
        if head: d = p[-1] - p[-2]; d /= np.hypot(*d); n = np.array([-d[1], d[0]]); q[-1] = p[-1] - .05 * d; s.a.add_patch(Polygon([p[-1], p[-1] - .075 * d + .029 * n, p[-1] - .075 * d - .029 * n], closed=True, fc=c, ec='none', zorder=z + 1))
        s.a.plot(q[:, 0], q[:, 1], color=c, lw=lw, ls=ls, zorder=z, solid_joinstyle='miter', solid_capstyle='butt')
    def check(s, tol=.012):
        s.f.canvas.draw(); iv = s.a.transData.inverted(); bb = [(o, iv.transform(o.get_window_extent().get_points()).ravel()) for o in s.T]; out = []; seg = [(i, a, b, t and j == 0) for i, (p, t) in enumerate(s.L) for j, (a, b) in enumerate(zip(p, p[1:]))]
        name = lambda o: repr(o.get_text()[:40])
        def hit(a, b, r, g):   # does the segment enter the rectangle r grown by g?
            lo, hi = 0., 1.; d = b - a
            for k in (0, 1):
                l, u = r[k] - g, r[k + 2] + g
                if abs(d[k]) < 1e-12:
                    if not l < a[k] < u: return False
                else: x, y = sorted(((l - a[k]) / d[k], (u - a[k]) / d[k])); lo, hi = max(lo, x), min(hi, y)
            return hi - lo > 1e-9
        def dist(a, b, c, d):
            cr = lambda u, v: u[0] * v[1] - u[1] * v[0]; f = lambda p, u, v: np.hypot(*(p - u - np.clip(np.dot(p - u, v - u) / max(np.dot(v - u, v - u), 1e-12), 0, 1) * (v - u))); X = cr(b - a, d - c)
            if abs(X) > 1e-12:
                t, u = cr(c - a, d - c) / X, cr(c - a, b - a) / X
                if 0 <= t <= 1 and 0 <= u <= 1: return 0.
            return min(f(a, c, d), f(b, c, d), f(c, a, b), f(d, a, b))
        for x in range(len(seg)):
            i, a, b, t = seg[x]
            for j, c, d, u in seg[x + 1:]:
                if i != j and not (t or u) and dist(a, b, c, d) < .03: out.append(f'connectors {i} and {j} meet near {a.round(2)}')
            for o, r in bb:
                if hit(a, b, r, tol): out.append(f'connector {i} runs through text {name(o)}')
            for r in s.B:
                if len(r) == 4 and hit(a, b, r, -.004): out.append(f'connector {i} runs through the box at {np.round(r[:2], 2)}')
            for r in s.I:
                if hit(a, b, r, 0): out.append(f'connector {i} runs through the icon at {np.round(r[:2], 2)}')
        ov = lambda r, q, g=0: min(r[2], q[2]) - max(r[0], q[0]) > g and min(r[3], q[3]) - max(r[1], q[1]) > g
        for x in range(len(bb)):
            o, r = bb[x]
            if r[0] < 0 or r[1] < 0 or r[2] > s.w or r[3] > s.h: out.append(f'text {name(o)} leaves the figure')
            out += [f'texts {name(o)} and {name(q)} overlap' for q, u in bb[x + 1:] if ov(r, u, .004)] + [f'text {name(o)} on an icon' for u in s.I if ov(r, u, .004)]
            out += [f'text {name(o)} crosses the edge of the box at {np.round(u[:2], 2)}' for u in s.B if len(u) == 4 and ov(r, u, .0) and not (u[0] < r[0] and u[1] < r[1] and r[2] < u[2] and r[3] < u[3])]
        return out
