import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib
from matplotlib import font_manager

from pituplots.errors import PituplotsWarning
from pituplots.style.defaults import THEME

HERE = Path(__file__).parent / "themes"
NAMES = ("paper", "slides", "report", "dark", "poster", "minimal", "house", "journal", "memo", "talk", "atlas",
         "mono", "darkgrid", "slate", "graphpaper", "hairline", "panel")
FONTS = {"lm_roman": ("DejaVu Serif", 3, "cm"), "lm_sans": ("DejaVu Sans", 3, "custom"),
         "source_sans": ("DejaVu Sans", 3, "custom"), "lato": ("DejaVu Sans", 42, "custom"),
         "carlito": ("DejaVu Sans", 42, "custom")}
COLORED = ("curves", "fmd", "uhs", "residuals")
# rcParams that only exist in newer matplotlib; dropped where missing
NEWER_RC = {"legend.linewidth"}

# rcParams values from before the active theme, so the next one starts clean
SAVED = {}


def load_theme(name):
    """The ``rc`` and ``style`` of a packaged theme or a YAML file, merged over ``base``.

    A file may set ``extends: <theme>`` to start from another one. Families in
    ``style`` merge key by key. ``palette`` names a categorical palette for the
    colour cycle and the plot families, ``cmap`` a colormap, and ``cycle`` a
    property cycle (``color``, ``linestyle``, ``marker`` ... lists of one
    length).

    Parameters
    ----------
    name : str or Path
        A packaged theme name, or a ``.yaml`` path.

    Returns
    -------
    dict
        ``{"rc": {...}, "style": {family: {...}}}``
    """
    import yaml

    p = Path(name)
    if p.suffix in (".yaml", ".yml"):
        if not p.is_file():
            raise FileNotFoundError(p)
    elif name in NAMES or name == "base":
        p = HERE / f"{name}.yaml"
    else:
        raise ValueError(f"unknown theme {name!r}, have {list(NAMES)} or a .yaml path")
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    bad = set(d) - {"rc", "style", "extends", "palette", "cmap", "cycle"}
    if bad:
        raise ValueError(f"{p.name}: unknown keys {sorted(bad)}, expected rc, style, extends, palette, cmap, cycle")
    parent = load_theme(d["extends"]) if d.get("extends") else (
        {"rc": {}, "style": {}} if name == "base" else load_theme("base"))
    style = {f: dict(v) for f, v in parent["style"].items()}
    for f, v in (d.get("style") or {}).items():
        style[f] = {**style.get(f, {}), **v}
    rc = {**parent["rc"], **(d.get("rc") or {})}
    if d.get("palette") or d.get("cycle"):
        from cycler import cycler

        from pituplots.style.palettes import palette

        if d.get("palette"):
            c = palette(d["palette"])
            rc["axes.prop_cycle"] = cycler(color=c)
            for f in COLORED:
                style[f] = {"colors": c, **style.get(f, {})}
            style["disagg"] = {"trt_colors": c, **style.get("disagg", {})}
            for f in ("mechanisms", "kaverina"):
                style[f] = {"palette": d["palette"], **style.get(f, {})}
        if d.get("cycle"):
            n = {len(v) for v in d["cycle"].values()}
            if len(n) != 1:
                raise ValueError(f"{p.name}: the lists of cycle must have one length")
            rc["axes.prop_cycle"] = cycler(**d["cycle"])
    if d.get("cmap"):
        rc["image.cmap"] = d["cmap"]
        for f in ("grid", "sites"):
            style[f] = {"cmap": d["cmap"], **style.get(f, {})}
    for k in NEWER_RC & (rc.keys() - matplotlib.rcParams.keys()):
        rc.pop(k)
    bad = [k for k in rc if k not in matplotlib.rcParams]
    if bad:
        raise ValueError(f"{p.name}: unknown rcParams {bad}")
    return {"rc": rc, "style": style}


def sized(size):
    """rcParams of a font size in pt, with ticks and lines scaled to match (7 pt is 1x)."""
    k = size / 7
    rc = {"font.size": size, "axes.titlesize": size + 1, "axes.labelsize": size, "legend.fontsize": size - 0.5,
            "legend.title_fontsize": size, "xtick.labelsize": size - 0.5, "ytick.labelsize": size - 0.5,
            "xtick.major.size": 2 * k, "ytick.major.size": 2 * k, "xtick.minor.size": k, "ytick.minor.size": k,
            "xtick.major.width": 0.5 * k, "ytick.major.width": 0.5 * k, "axes.linewidth": 0.6 * k,
            "legend.linewidth": 0.4 * k, "lines.linewidth": k, "lines.markersize": 3 * k}
    return {a: b for a, b in rc.items() if a in matplotlib.rcParams or a not in NEWER_RC}


def font_rc(font):
    """rcParams of a bundled font, registered with matplotlib on first use."""
    if font not in FONTS:
        raise ValueError(f"font must be one of {list(FONTS)} or None, not {font!r}")
    fm = font_manager.fontManager
    have = {f.fname for f in fm.ttflist}
    here = Path(__file__).parent / "fonts" / font
    files = sorted(here.glob("*.[ot]tf"))
    for f in files:
        if str(f) not in have:
            fm.addfont(str(f))
    # the bundled faces win ties with installed copies of the same family (other optical sizes)
    fm.ttflist.sort(key=lambda f: not f.fname.startswith(str(here)))
    if hasattr(fm, "_findfont_cached"):
        fm._findfont_cached.cache_clear()
    name = font_manager.FontProperties(fname=str(files[0])).get_name()
    fallback, fonttype, math = FONTS[font]
    rc = {"font.family": [name, fallback], "pdf.fonttype": fonttype, "ps.fonttype": fonttype,
          "mathtext.fontset": math}
    if math == "custom":
        rc.update({"mathtext.rm": name, "mathtext.it": f"{name}:italic", "mathtext.bf": f"{name}:bold"})
    return rc


def use_theme(name, size=None, font=None, background=None):
    """Apply a theme until the session ends or another theme replaces it.

    Sets rcParams and the per-family style layer, so the order is package
    defaults < theme < explicit keywords. The rcParams of a previous theme are
    restored first. Ubuntu is used if installed; DejaVu Sans otherwise, with a
    warning. Emphasis comes from size, not weight.

    Parameters
    ----------
    name : str or Path
        A packaged theme (``NAMES``: ``"paper"``, ``"report"``,
        ``"journal"``, ``"memo"``, ``"talk"``, ``"darkgrid"`` ...), or a YAML file with
        ``rc``, ``style`` and optionally ``extends``, ``palette``, ``cmap``
        and ``cycle``.
    size : float, optional
        Font size in pt; tick lengths and widths and line widths scale with
        it (7 for a page, 16 for a slide).
    font : {"lm_roman", "lm_sans", "source_sans", "lato", "carlito"}, optional
        A bundled font, with mathtext to match (Computer Modern for
        ``lm_roman``). Default the theme's: Ubuntu if installed.
    background : color, optional
        Figure background, e.g. ``"white"``. The newer themes save with a
        transparent figure (the panels keep their fill).
    """
    t = load_theme(name)
    if background is not None:
        t["rc"].update({"figure.facecolor": background, "savefig.facecolor": background})
    if size is not None:
        if size <= 0:
            raise ValueError(f"size must be positive, not {size}")
        t["rc"].update(sized(size))
    if font is not None:
        rc = {**t["rc"], **font_rc(font)}
    else:
        fm = font_manager.fontManager
        if not any(f.name == "Ubuntu" for f in fm.ttflist):
            for f in font_manager.findSystemFonts():
                if Path(f).name.startswith("Ubuntu"):
                    fm.addfont(f)
        fam = ["Ubuntu", "DejaVu Sans"]
        if not any(f.name == "Ubuntu" for f in fm.ttflist):
            warnings.warn("Ubuntu font not found, using DejaVu Sans", PituplotsWarning, stacklevel=2)
            fam = ["DejaVu Sans"]
        rc = {**t["rc"], "font.family": fam}
    matplotlib.rcParams.update(SAVED)
    SAVED.clear()
    SAVED.update({k: matplotlib.rcParams[k] for k in rc})
    matplotlib.rcParams.update(rc)
    THEME.clear()
    THEME.update(t["style"])


@contextmanager
def theme(name, size=None, font=None, background=None):
    """Apply a theme inside a ``with`` block, and restore everything on exit.

    Save the figure inside the block: some settings, such as gridline labels
    and font embedding, are read when the figure is drawn.

    Parameters
    ----------
    name : str or Path
    size, font, background : optional
        As in ``use_theme``.
    """
    style, saved = dict(THEME), dict(SAVED)
    try:
        with matplotlib.rc_context():
            use_theme(name, size, font, background)
            yield
    finally:
        THEME.clear()
        THEME.update(style)
        SAVED.clear()
        SAVED.update(saved)
