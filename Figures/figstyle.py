"""Shared style for figures that go into a paper, a supplement or a reply to reviewers.

Copy this file next to the figure script (or put its folder on sys.path) and use it like this:

    import figstyle as fs
    fs.style()                                   # serif, matches a Times manuscript
    fig, axes = fs.figure(fs.TEXT_WIDTH_MM, 60, ncols=2)
    ...
    fs.letter(axes[0], "(a)")
    fs.save(fig, OUT / "Fig_Name")               # Fig_Name.pdf and Fig_Name.png

Everything here is a default. Change a value in the figure script when the figure needs it,
and say why in a comment.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Width of the text block in mm. A figure made at this width is included with
# width=\textwidth and prints unscaled, so 10 pt in the script is 10 pt on the page.
# 131.2 mm is the Springer Nature class (sn-jnl). For another class, put \the\textwidth in the
# document once, read the value in pt from the log and convert with pt_to_mm.
TEXT_WIDTH_MM = 131.2


def pt_to_mm(points):
    return points / 72.27 * 25.4


# Three accents that stay apart in print and for colour-blind readers (ColorBrewer Dark2),
# one blue and one red for single-accent figures, and greys for everything else.
ORANGE, GREEN, PURPLE = "#d95f02", "#1b9e77", "#7570b3"
BLUE, RED = "#386cb0", "#b3241c"
INK, DARK, MUTED, RULE, PALE, FILL = "0.10", "0.25", "0.45", "0.55", "0.68", "0.94"

# For an ordered variable such as temperature, from cold to hot. Take the first n for n levels
# below four, or ordered(n) for an even spread.
COLD_TO_HOT = [BLUE, PURPLE, ORANGE, RED]


def ordered(n):
    """n colours from cold to hot for an ordered variable (temperature, dose, time)."""
    if n <= 1:
        return [INK]
    picks = {2: (0, 3), 3: (0, 2, 3), 4: (0, 1, 2, 3)}
    if n in picks:
        return [COLD_TO_HOT[i] for i in picks[n]]
    from matplotlib import colormaps
    return [colormaps["plasma"](0.05 + 0.8 * i / (n - 1)) for i in range(n)]


def tint(colour, amount=0.55):
    """A paler version of a colour (amount 0 is the colour, 1 is white). For the single runs
    behind a mean line, or for a band."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(colour)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


SERIF = ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"]
SANS = ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"]


def style(font="serif", size=10.0):
    """Set the look. font is "serif", "sans" or the name of a font family.

    Sizes: axis labels at `size`, tick labels one point smaller, legends and notes 1.5 smaller.
    """
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}

    def first_installed(names):          # a list of fallbacks makes matplotlib warn on every text
        found = [n for n in names if n in installed]
        if found[0] != names[0]:
            print(f"figstyle: {names[0]} is not installed, using {found[0]}")
        return found[0]

    if font == "serif":
        family, maths = first_installed(SERIF), "stix"
    elif font == "sans":
        family, maths = first_installed(SANS), "dejavusans"
    else:
        family, maths = font, "stix"
    plt.rcParams.update({
        "font.family": family, "mathtext.fontset": maths,
        "font.size": size, "axes.labelsize": size, "axes.titlesize": size,
        "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.fontsize": size - 1.5,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.1, "lines.markersize": 5.0, "lines.markeredgewidth": 1.1,
        "errorbar.capsize": 2.2,
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
        "legend.borderaxespad": 0.3,
        "axes.grid": False, "figure.dpi": 150,
        "pdf.fonttype": 42, "ps.fonttype": 42,      # text stays text in the PDF, fonts embedded
        "svg.fonttype": "none",
    })


def figure(width_mm=TEXT_WIDTH_MM, height_mm=60.0, nrows=1, ncols=1, **kwargs):
    """plt.subplots with the size in mm. Finish with fig.tight_layout(pad=0.4, w_pad=1.4)."""
    return plt.subplots(nrows, ncols, figsize=(width_mm / 25.4, height_mm / 25.4), **kwargs)


def axes_mm(fig, left, bottom, width, height):
    """An axes placed in mm from the lower left corner of the figure.

    For layouts that tight_layout cannot do (a schematic beside two stacked plots, say).
    """
    w, h = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def letter(ax, text, pad=4):
    """Panel letter, bold, above the upper left corner of the frame: letter(ax, "(a)")."""
    ax.set_title(text, loc="left", fontweight="bold", fontsize=plt.rcParams["font.size"], pad=pad)


def letters(axes, pad=4):
    for ax, char in zip(axes, "abcdefghijkl"):
        letter(ax, f"({char})", pad)


def plain_log_axis(axis, ticks):
    """Log axis with a few chosen ticks written as plain numbers (1, 2, 5) and no minor ticks."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def legend(ax, **kwargs):
    """ax.legend without the error bars in the keys: each key shows the marker or line only."""
    from matplotlib.container import ErrorbarContainer
    handles, labels = ax.get_legend_handles_labels()
    handles = [h[0] if isinstance(h, ErrorbarContainer) else h for h in handles]
    lines = [h for h in handles if hasattr(h, "get_linestyle")]
    if lines and all(h.get_linestyle() in ("None", "none", "", " ") for h in lines):
        kwargs.setdefault("handlelength", 1.0)      # markers only: no gap left for a line
    return ax.legend(handles, labels, **kwargs)


def check_pdf(path):
    """Print the page size of a saved PDF in mm, to confirm the figure has its final size."""
    import re
    data = Path(path).read_bytes()
    found = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", data)
    if not found:
        print("check_pdf: no page size found in", path)
        return None
    x0, y0, x1, y1 = (float(v) for v in found.groups())
    size = ((x1 - x0) / 72 * 25.4, (y1 - y0) / 72 * 25.4)
    fonts = sorted({m.decode("latin-1") for m in re.findall(rb"/FontName\s*/([A-Za-z0-9+\-]+)", data)})
    print("check_pdf: %.1f x %.1f mm" % size, "| fonts:", ", ".join(fonts) if fonts else "not listed in plain text")
    return size


def marker(colour, shape="o", filled=True, **kwargs):
    """Keyword arguments for ax.plot or ax.errorbar. Open and filled symbols of one colour
    separate two related series (measured and fitted, with and without) without a new hue."""
    kw = dict(marker=shape, color=colour, mec=colour, mfc=colour if filled else "white")
    kw.update(kwargs)
    return kw


def save(fig, stem, dpi=600, close=True):
    """Write <stem>.pdf (for the manuscript) and <stem>.png (for looking at and for slides)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    if close:
        plt.close(fig)
    print("figure written:", stem.with_suffix(".pdf"), "and .png")
    check_pdf(stem.with_suffix(".pdf"))


# ---------------------------------------------------------------- schematics

def canvas_mm(ax, frame=True):
    """Turn an axes into a drawing board with one unit equal to one mm on the page.

    Returns (width, height) in mm. Positions and sizes of boxes and arrows are then plain mm,
    so text of a known point size fits a box of a known size. Call after the axes has its final
    position (after add_axes, GridSpec with fixed margins or axes_mm, not before tight_layout).
    """
    fig = ax.figure
    box = ax.get_position()
    width = box.width * fig.get_figwidth() * 25.4
    height = box.height * fig.get_figheight() * 25.4
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(frame)
        spine.set_linewidth(0.8)
    return width, height


def box(ax, x, y, width, height, label=None, edge=INK, face="white", sub=None, lw=1.3, rounding=1.5, fontsize=9):
    """Rounded box centred on (x, y), with a label and an optional smaller second line."""
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle=f"round,pad=0.0,rounding_size={rounding}", fc=face, ec=edge, lw=lw, zorder=3))
    if label is not None:
        ax.text(x, y + (2.0 if sub is not None else 0.0), label, ha="center", va="center", fontsize=fontsize, zorder=4)
    if sub is not None:
        ax.text(x, y - 2.5, sub, ha="center", va="center", fontsize=fontsize - 0.5, color="0.35", zorder=4)


def arrow(ax, start, end, lw=0.9, colour=DARK, head=9.0):
    """Straight arrow with a solid head. For flows, make lw follow the square root of the count
    (0.9 + 2.6 * sqrt(count / largest)) so that a rare path stays visible beside a common one."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=head, lw=lw, color=colour,
                                 shrinkA=0, shrinkB=0, zorder=2, joinstyle="miter", capstyle="butt"))
