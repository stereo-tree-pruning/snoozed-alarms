"""Common figure style: small sans-serif type, thin black axes without a grid, muted colours, outlined markers, bold panel letters."""
import os, sys, glob, json, numpy as np, pandas as pd, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get('T5_OUT') or os.path.join(H, '..', 'results'); O = os.path.join(H, '..', 'figures'); FULL, COL = 7.0, 3.35
INK, SEC, GRID, EDGE, LINE, PALE = '#111111', '#59606b', '#e4e7ec', '#1f2937', '#4b5563', '#f1f3f6'
C = C_ = dict(blue='#3965bb', orange='#e0813c', aqua='#2fa08c', violet='#9a76cf', grey='#a3a8b0'); TINT = dict(blue='#dfe7f5', orange='#fae6d8', aqua='#d5ece8', violet='#ebe4f6', grey='#eceef1'); DARK = dict(blue='#2b4f99', orange='#b45a18', aqua='#1f7466', violet='#6f4cab', grey='#59606b')
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.fallback': 'stixsans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.2, 'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'legend.fontsize': 6.4,
    'axes.edgecolor': INK, 'axes.linewidth': .55, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'axes.axisbelow': True, 'axes.labelpad': 2, 'lines.linewidth': 1.3, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': .55, 'ytick.major.width': .55, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8})
DOT = dict(mec=EDGE, mew=.45)
def panel(a, letter, title='', dx=-.3, dy=.075):
    """bold panel letter dx inches from the left edge of the axes, title above the axes"""
    t = a.figure.dpi_scale_trans; off = lambda x: a.transAxes + mpl.transforms.ScaledTranslation(x, dy, t); letter and a.text(0, 1, letter, transform=off(dx), fontsize=9, weight='bold', va='baseline', ha='left'); a.text(0, 1, title, transform=off(0 if dx else .13), fontsize=7.2, va='baseline', ha='left')
def save(f, n): f.savefig(os.path.join(O, n + '.pdf'), metadata=dict(Author='', Creator='', Producer='', Title='')); f.savefig(os.path.join(O, n + '.png'), dpi=200); plt.close(f); print(n)
load = lambda k: pd.concat(map(pd.read_csv, sorted(glob.glob(os.path.join(R, k)))))
