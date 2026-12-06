"""Shared publication figure style (figures4papers house style, per the scientific-figure-making skill).

Blue = key method (direct readout), red = contrast/baseline (free generation), green = improvement (debiasing),
teal = second alternative, neutral grey = reference. Sans-serif type, no top/right spines, frameless legends,
black bar edges plus hatching so bars stay distinct in grayscale print, vector PDF + 300 dpi PNG export.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

PALETTE = {
    'blue_main': '#0F4D92', 'blue_secondary': '#3775BA',
    'green_1': '#DDF3DE', 'green_2': '#AADCA9', 'green_3': '#8BCF8B',
    'red_1': '#F6CFCB', 'red_2': '#E9A6A1', 'red_strong': '#B64342',
    'neutral': '#CFCECE', 'grey_mid': '#767676', 'grey_dark': '#4D4D4D', 'ink': '#272727',
    'highlight': '#FFD700', 'teal': '#42949E', 'violet': '#9A4D8E',
}
# semantic colours / hatches for the output formats used throughout the paper
ARM_COLORS = {'direct': PALETTE['blue_main'], 'json': PALETTE['red_strong'], 'prefix': PALETTE['teal'],
              'debiased': PALETTE['green_3']}
ARM_HATCH = {'direct': '', 'json': '////', 'prefix': '....', 'debiased': ''}
ARM_NAME = {'direct': 'D direct readout', 'json': 'G free JSON', 'prefix': 'P prefix-forced', 'debiased': 'D+debias'}


def _sans():
    available = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in ('Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans') if f in available] + ['sans-serif']


def apply_style(font_size=7.5, axes_linewidth=0.8):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': _sans(), 'font.size': font_size,
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': axes_linewidth,
        'axes.edgecolor': PALETTE['ink'], 'axes.labelcolor': PALETTE['ink'], 'text.color': PALETTE['ink'],
        'xtick.color': PALETTE['ink'], 'ytick.color': PALETTE['ink'], 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 130,
        'hatch.linewidth': 0.5, 'mathtext.fontset': 'dejavusans'})


def panel_label(ax, letter, dx=-0.08, dy=1.06):
    ax.text(dx, dy, f'({letter})', transform=ax.transAxes, fontweight='bold', fontsize=plt.rcParams['font.size'] + 1)


def save_fig(fig, stem, pad=0.05):
    """Vector PDF for LaTeX plus a 300 dpi PNG for inspection."""
    stem = Path(stem)
    fig.savefig(stem.with_suffix('.pdf'), pad_inches=pad, bbox_inches='tight')
    fig.savefig(stem.with_suffix('.png'), dpi=300, pad_inches=pad, bbox_inches='tight')
