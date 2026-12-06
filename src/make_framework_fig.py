"""Framework schematic for the paper (vector PDF, house style). Usage: python hpc/make_framework_fig.py OUT_DIR PAPER_NUMBERS_JSON"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from fig_style import ARM_COLORS, PALETTE, apply_style, save_fig  # noqa: E402

out = Path(sys.argv[1])
N_EXAMPLES = json.loads(Path(sys.argv[2]).read_text())['examples']
out.mkdir(parents=True, exist_ok=True)
apply_style(font_size=6)
GREY, GREEN = PALETTE['grey_dark'], PALETTE['green_3']
fig, ax = plt.subplots(figsize=(3.35, 1.75))
ax.set_xlim(0, 100), ax.set_ylim(0, 70), ax.axis('off')
BODIES, TITLES = [], []


def fit(t, x, y, w, h, pad=1.6, min_size=3.6):
    """Shrink a text artist until its rendered extent lies inside the data-space box (x, y, w, h)."""
    fig.canvas.draw()
    while t.get_fontsize() > min_size:
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        if bb.x0 >= x + pad and bb.x1 <= x + w - pad and bb.y0 >= y + 0.6 and bb.y1 <= y + h - 0.6:
            return
        t.set_fontsize(t.get_fontsize() - 0.15)
        fig.canvas.draw()


def box(x, y, w, h, text, color, fill=0.14, weight='normal', dashed=False, edge=None):
    style = dict(boxstyle='round,pad=0.3,rounding_size=1.4')
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc=color, ec='none', alpha=fill, **style))
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc='none', ec=edge or color, lw=0.8, ls='--' if dashed else '-', **style))
    if text:
        t = ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', size=6, fontweight=weight, linespacing=1.2)
        fit(t, x, y, w, h)
        BODIES.append(t)


def arrow(x0, y0, x1, y1, color=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=5, lw=0.7, color=color, shrinkA=0, shrinkB=0))


def line(xs, ys, color=GREY):
    ax.plot(xs, ys, color=color, lw=0.7, solid_capstyle='butt')


# row 1: example -> prompt -> frozen model
box(0.5, 56, 23, 12, 'Test example\n(K labels)', GREY, edge=GREY)
box(29.5, 56, 33, 12, 'Prompt: instruction,\ncode list, input', GREY, edge=GREY)
box(69, 56, 30.5, 12, 'Frozen Qwen2.5\n(not updated)', GREEN, fill=0.35, weight='bold', edge=PALETTE['blue_main'])
arrow(24.1, 62, 28.9, 62), arrow(63.1, 62, 68.4, 62)
# fan-out bus from the frozen model to the three arms
line([84.2, 84.2], [55.6, 52]), line([16.5, 84.2], [52, 52])
arms = [(0.5, 'direct', 'D direct readout', 'append prefix,\nargmax over codes\nalways valid'),
        (34.0, 'json', 'G free JSON', 'decode \u226424 tokens\nstrict JSON parse\ninvalid = error'),
        (67.6, 'prefix', 'P prefix-forced', 'append prefix,\ndecode \u22646 tokens\nstrict JSON parse')]
for x, key, title, body in arms:
    c = ARM_COLORS[key]
    box(x, 25, 32, 23, '', c, fill=0.12)
    t1 = ax.text(x + 16, 44.3, title, ha='center', va='center', fontweight='bold', size=6, color=c)
    fit(t1, x, 40.5, 32, 7.5)
    TITLES.append(t1)
    t2 = ax.text(x + 16, 33.2, body, ha='center', va='center', size=6, linespacing=1.2)
    fit(t2, x, 25.5, 32, 15.5)
    BODIES.append(t2)
    arrow(x + 16, 52, x + 16, 48.7, color=c)
    line([x + 16, x + 16], [24.6, 21.5], color=c)
# arms -> metrics bus
line([16.5, 83.6], [21.5, 21.5]), arrow(74, 21.5, 74, 17.6)
box(0.5, 2, 44, 14.5, 'Controls: majority class,\ndebiasing, shuffled codes,\n0.5B\u20137B models', GREY, fill=0.06, dashed=True, edge=GREY)
box(52, 2, 47.5, 14.5, f'Metrics ({N_EXAMPLES:,} rows):\naccuracy, invalid rate,\nlatency, ECE', GREY, fill=0.06, edge=GREY)
# one font size for all body text and one for all titles (the smallest that fits everywhere)
for group in (BODIES, TITLES):
    m = min(t.get_fontsize() for t in group)
    for t in group:
        t.set_fontsize(m)
print('final font sizes (pt): body %.2f, titles %.2f' % (min(t.get_fontsize() for t in BODIES), min(t.get_fontsize() for t in TITLES)))
save_fig(fig, out / 'fig0_framework', pad=0.02)
print('wrote', out / 'fig0_framework.pdf')
