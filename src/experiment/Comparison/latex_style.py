"""
Shared "LaTeX-y" matplotlib style for the cross-approach comparison plots in
this package, following the publication-quality-plot recipe from
https://basemrajjoub.com/programming/2026/03/17/matplotlib-latex-plots:
serif (Computer Modern) fonts via `text.usetex`, an Okabe-Ito colorblind-safe
palette, inward ticks, tight margins, and mm-based single/double-column
figure sizing.

Usage
-----
    from experiment.Comparison.latex_style import LatexStyleConfig, apply_latex_style

    style = LatexStyleConfig(font_size=10, palette=LatexStyleConfig.OKABE_ITO)
    apply_latex_style(style)          # call once, before creating any figure

    fig, ax = plt.subplots(figsize=style.figsize("single"))
    ...

Every knob (font sizes, palette, whether to use real LaTeX, column widths) is
a field on `LatexStyleConfig`, so a script can tweak the look (e.g. a larger
font for a poster, a different palette) without touching this file -- pass a
customized `LatexStyleConfig` instance to `apply_latex_style()` and to any
`*_style` argument the plotting functions in `multi_run_comparison.py` take.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import List, Literal, Tuple

import matplotlib as mpl


@dataclass
class LatexStyleConfig:
    """
    Every field here maps directly onto an `mpl.rcParams` entry (see
    `apply_latex_style`) or a figure-sizing convention used throughout
    `multi_run_comparison.py`. Change any field and re-call
    `apply_latex_style(cfg)` to update the global look.
    """

    # ── typography ───────────────────────────────────────────────────────
    use_tex:        bool  = True     # real LaTeX rendering; auto-disabled if no LaTeX install found
    font_family:    str   = "serif"  # Computer Modern = default LaTeX font
    font_size:      int   = 10       # body text, matches most journals
    label_size:     int   = 10       # axis labels
    tick_size:      int   = 9
    legend_size:    int   = 9
    title_size:     int   = 11
    latex_preamble: str   = r"\usepackage{amsmath}\usepackage{amssymb}"

    # ── color palette ────────────────────────────────────────────────────
    # Okabe-Ito: colorblind-safe, the recipe's recommended categorical palette.
    OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442"]
    palette:        List[str] = field(default_factory=lambda: list(LatexStyleConfig.OKABE_ITO))

    # ── line / axis styling ──────────────────────────────────────────────
    line_width:     float = 1.5
    axis_width:     float = 0.8
    grid_alpha:     float = 0.3
    tick_direction:  Literal["in", "out", "inout"] = "in"

    # ── figure sizing (mm, converted to inches internally) ──────────────
    single_column_mm: float = 85.0
    double_column_mm: float = 170.0
    default_height_mm: float = 70.0

    # ── export ───────────────────────────────────────────────────────────
    dpi: int = 300

    # ------------------------------------------------------------------
    def figsize(self, width: Literal["single", "double"] = "single", height_mm: float = None) -> Tuple[float, float]:
        """Returns a matplotlib `figsize` tuple (inches) from the configured column widths."""
        mm = 1 / 25.4
        width_mm = self.single_column_mm if width == "single" else self.double_column_mm
        height_mm = height_mm if height_mm is not None else self.default_height_mm
        return (width_mm * mm, height_mm * mm)

    def color(self, i: int) -> str:
        """Palette color for series index `i`, wrapping around if there are more series than colors."""
        return self.palette[i % len(self.palette)]


def _latex_available() -> bool:
    return shutil.which("latex") is not None or shutil.which("pdflatex") is not None


def apply_latex_style(cfg: LatexStyleConfig = None) -> LatexStyleConfig:
    """
    Applies `cfg` (or a default `LatexStyleConfig()`) to `matplotlib.rcParams`.
    Call once at the top of a plotting script, before any figure is created.

    If `cfg.use_tex` is True but no LaTeX install is found, falls back to
    `text.usetex=False` with the Computer Modern mathtext font instead of
    crashing, exactly as the style guide recommends for machines without a
    TeX distribution.

    Returns the (possibly use_tex-adjusted) config, so callers can check
    whether real LaTeX ended up being used.
    """
    cfg = cfg or LatexStyleConfig()

    use_tex = cfg.use_tex and _latex_available()

    rc = {
        "text.usetex":     use_tex,
        "font.family":     cfg.font_family,
        "font.size":       cfg.font_size,
        "axes.titlesize":  cfg.title_size,
        "axes.labelsize":  cfg.label_size,
        "xtick.labelsize": cfg.tick_size,
        "ytick.labelsize": cfg.tick_size,
        "legend.fontsize": cfg.legend_size,

        "axes.prop_cycle": mpl.cycler("color", cfg.palette),

        "lines.linewidth": cfg.line_width,
        "axes.linewidth":  cfg.axis_width,

        "xtick.direction": cfg.tick_direction,
        "ytick.direction": cfg.tick_direction,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,

        "axes.grid":       True,
        "grid.alpha":       cfg.grid_alpha,
        "grid.linestyle":  "--",

        "legend.frameon":  False,
        "axes.xmargin":    0.02,
        "axes.ymargin":    0.02,

        "errorbar.capsize": 3,
        "lines.markersize": 4,

        "savefig.dpi":     cfg.dpi,
        "savefig.bbox":    "tight",
        "figure.dpi":      cfg.dpi,
    }

    if use_tex:
        rc["text.latex.preamble"] = cfg.latex_preamble
    else:
        rc["mathtext.fontset"] = "cm"

    mpl.rcParams.update(rc)

    cfg.use_tex = use_tex
    return cfg
