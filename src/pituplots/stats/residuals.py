import numpy as np
import pandas as pd

from pituplots.stats.catalogs import new_axes
from pituplots.style.axes import darkgrid
from pituplots.style.defaults import resolve

LABEL = {"rrup": "Rrup (km)", "rjb": "Rjb (km)", "repi": "Repi (km)", "rhypo": "Rhypo (km)", "mw": "Mw",
         "vs30": "Vs30 (m/s)", "hypo_depth": "Hypocentral depth (km)"}
LOG = ("rrup", "rjb", "repi", "rhypo", "vs30")


def plain_log(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def split(kw):
    dg = resolve("darkgrid")
    return {k: kw.pop(k) for k in list(kw) if k in dg}, resolve("residuals", **kw)


def column(data, name):
    if isinstance(data, pd.DataFrame):
        if name not in data:
            raise ValueError(f"no column {name!r} in {list(data.columns)}")
        return data[name].to_numpy()
    raise TypeError(f"data must be a DataFrame, not {type(data).__name__}")


def binned(x, y, bins=10, min_count=3, log=False):
    """Mean and standard error of ``y`` in bins of ``x``.

    Parameters
    ----------
    x, y : array_like
    bins : int or sequence
        Number of bins over the range of ``x`` (log-spaced with ``log``), or
        their edges.
    min_count : int
        Bins with fewer values are left out.
    log : bool

    Returns
    -------
    DataFrame
        ``lo``, ``hi``, ``x`` (mean of x), ``mean``, ``se`` and ``n`` per kept
        bin; ``se`` is NaN for a bin of one value.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) if log else True)
    x, y = x[ok], y[ok]
    if np.ndim(bins) == 0:
        if x.size == 0:
            return pd.DataFrame(columns=["lo", "hi", "x", "mean", "se", "n"])
        lo, hi = x.min(), x.max()
        e = np.geomspace(lo, hi, int(bins) + 1) if log else np.linspace(lo, hi, int(bins) + 1)
    else:
        e = np.asarray(bins, float)
        if e.ndim != 1 or e.size < 2 or not (np.diff(e) > 0).all():
            raise ValueError("bins must be a count or ascending edges")
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, e.size - 2)
    k[(x < e[0]) | (x > e[-1])] = -1
    rows = []
    for i in range(e.size - 1):
        v, u = y[k == i], x[k == i]
        if v.size >= max(min_count, 1):
            rows.append({"lo": e[i], "hi": e[i + 1], "x": u.mean(), "mean": v.mean(),
                         "se": v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan, "n": v.size})
    return pd.DataFrame(rows, columns=["lo", "hi", "x", "mean", "se", "n"])


def plot_coverage(data, ax=None, x="rrup", y="mw", measured=None, by=None, colors=None, xscale=None, title=True,
                  figsize=None, **kw):
    """Coverage of ground-motion records: magnitude against distance, filled where a site property is measured.

    Parameters
    ----------
    data : DataFrame
        One row per record.
    ax : Axes, optional
    x, y : str
        Columns, by default ``rrup`` and ``mw``.
    measured : str, optional
        Boolean column, e.g. ``vs30measured``: filled markers where True,
        open ones where False.
    by : str, optional
        Column of groups, one colour each.
    colors : list or dict, optional
    xscale : {"linear", "log"}, optional
        Default log for distances and Vs30.
    title : bool
        Count events (``event_id``) and records in the title.
    figsize : tuple, optional
    **kw
        ``color``, ``size``, ``alpha``, ``lw``, and the ``darkgrid`` keywords.

    Returns
    -------
    Axes
    """
    grid, st = split(kw)
    xv, yv = column(data, x).astype(float), column(data, y).astype(float)
    m = np.ones(len(xv), bool) if measured is None else column(data, measured).astype(bool)
    g = np.full(len(xv), "") if by is None else column(data, by).astype(str)
    keys = list(pd.unique(g))
    cs = colors or st["colors"]
    ax = new_axes(ax, figsize)
    name = (measured or "").replace("measured", "").strip("_") or measured or ""
    name = name[:1].upper() + name[1:]
    for i, k in enumerate(keys):
        c = cs.get(k, st["color"]) if isinstance(cs, dict) else (st["color"] if by is None else cs[i % len(cs)])
        s = g == k
        pre = f"{k}, " if by is not None else ""
        if measured is not None:
            ax.scatter(xv[s & ~m], yv[s & ~m], s=st["size"], facecolor="none", edgecolor=c, lw=st["lw"],
                       alpha=st["alpha"], label=f"{pre}{name} inferred")
        lab = f"{pre}{name} measured" if measured else (k or None)
        ax.scatter(xv[s & m], yv[s & m], s=st["size"], color=c, lw=0, alpha=st["alpha"], label=lab)
    sc = xscale or ("log" if x in LOG else "linear")
    if sc not in ("linear", "log"):
        raise ValueError(f"xscale must be 'linear' or 'log', not {sc!r}")
    if sc == "log":
        plain_log(ax)
    ax.set(xlabel=LABEL.get(x, x), ylabel=LABEL.get(y, y))
    if title:
        ev = f"{pd.unique(data['event_id']).size} events, " if "event_id" in data else ""
        ax.set_title(f"{ev}{len(xv)} records")
    darkgrid(ax, **grid)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", markerscale=1.5)
    return ax


def plot_residuals(data, ax=None, x="rrup", y="r", bins=8, by=None, scatter=None, min_count=3, colors=None,
                   xscale=None, labels=None, figsize=None, **kw):
    """Residuals against a predictor, with their binned mean and its standard error.

    Parameters
    ----------
    data : DataFrame
        One row per record (or per event, for event terms).
    ax : Axes, optional
    x : str
        Predictor column, e.g. ``rrup``, ``mw``, ``vs30``.
    y : str
        Residual column, e.g. ``r``, ``dw`` (within-event) or ``db``.
    bins : int or sequence
        As in ``binned``; log-spaced on a log axis.
    by : str, optional
        Column of models or groups: one binned line each.
    scatter : bool, optional
        Draw the residuals as dots; default only without ``by``.
    min_count : int
        Bins with fewer records are left out.
    colors : list or dict, optional
    xscale : {"linear", "log"}, optional
        Default log for distances and Vs30.
    labels : dict, optional
        Legend names of the groups.
    figsize : tuple, optional
    **kw
        ``scatter_color``, ``scatter_size``, ``scatter_alpha``, ``lw``,
        ``ms``, ``zero_color``, ``ylim``, ``title``, and the ``darkgrid``
        keywords.

    Returns
    -------
    Axes
    """
    grid, st = split(kw)
    xv, yv = column(data, x).astype(float), column(data, y).astype(float)
    g = np.full(len(xv), "") if by is None else column(data, by).astype(str)
    sc = xscale or ("log" if x in LOG else "linear")
    if sc not in ("linear", "log"):
        raise ValueError(f"xscale must be 'linear' or 'log', not {sc!r}")
    log = sc == "log"
    if np.ndim(bins) == 0:
        ok = np.isfinite(xv) & ((xv > 0) if log else True)
        if not ok.any():
            raise ValueError(f"no finite {x} values" + (" above 0 for a log axis" if log else ""))
        lo, hi = xv[ok].min(), xv[ok].max()
        bins = np.geomspace(lo, hi, int(bins) + 1) if log else np.linspace(lo, hi, int(bins) + 1)
    ax = new_axes(ax, figsize)
    if scatter if scatter is not None else by is None:
        ax.scatter(xv, yv, s=st["scatter_size"], color=st["scatter_color"], alpha=st["scatter_alpha"], lw=0,
                   rasterized=len(xv) > 2000, zorder=2)
    cs = colors or st["colors"]
    for i, k in enumerate(pd.unique(g)):
        s = g == k
        b = binned(xv[s], yv[s], bins, min_count, log)
        c = cs.get(k, "0.3") if isinstance(cs, dict) else cs[i % len(cs)]
        lab = (labels or {}).get(k, k) or None
        ax.errorbar(b.x, b["mean"], yerr=b.se, fmt="o-", color=c, lw=st["lw"], ms=st["ms"], mec="black",
                    mew=0.4, capsize=0, label=lab, zorder=4)
    ax.axhline(0, color=st["zero_color"], lw=1, zorder=3)
    if log:
        plain_log(ax)
    ax.set(xlabel=LABEL.get(x, x), ylabel="Residual, ln(observed / predicted)")
    if st.get("ylim"):
        ax.set_ylim(*st["ylim"])
    if st.get("title"):
        ax.set_title(st["title"])
    darkgrid(ax, **grid)
    if by is not None:
        ax.legend(loc="upper right")
    return ax


def plot_residual_hist(data, ax=None, z="z", by=None, bins=None, normal=True, stats=True, colors=None, labels=None,
                       figsize=None, **kw):
    """Histograms of normalised residuals against the standard normal.

    Parameters
    ----------
    data : DataFrame or array
        Normalised residuals ``z = r / sigma``, or a table with a ``z``
        column.
    ax : Axes, optional
    z : str
        Column of a table.
    by : str, optional
        Column of models or measures: one outline each.
    bins : sequence, optional
        Default from -5 to 5 every 0.25.
    normal : bool
        Shade N(0, 1).
    stats : bool
        Write the mean and standard deviation of each group.
    colors : list or dict, optional
    labels : dict, optional
    figsize : tuple, optional
    **kw
        ``lw``, ``normal_color``, ``fontsize``, and the ``darkgrid``
        keywords.

    Returns
    -------
    Axes
    """
    grid, st = split(kw)
    if isinstance(data, pd.DataFrame):
        zv = column(data, z).astype(float)
        g = np.full(len(zv), "") if by is None else column(data, by).astype(str)
    else:
        if by is not None:
            raise ValueError("by needs a table")
        zv = np.asarray(data, float).ravel()
        g = np.full(len(zv), "")
    e = np.arange(-5, 5.01, 0.25) if bins is None else np.asarray(bins, float)
    ax = new_axes(ax, figsize)
    if normal:
        from scipy.stats import norm

        u = np.linspace(e[0], e[-1], 200)
        ax.fill_between(u, norm.pdf(u), color=st["normal_color"], lw=0, label="N(0, 1)", zorder=2)
    cs = colors or st["colors"]
    txt = []
    for i, k in enumerate(pd.unique(g)):
        v = zv[(g == k) & np.isfinite(zv)]
        if not v.size:
            continue
        c = cs.get(k, "0.3") if isinstance(cs, dict) else cs[i % len(cs)]
        lab = (labels or {}).get(k, k)
        ax.hist(v, bins=e, density=True, histtype="step", lw=st["lw"], color=c, label=lab or "residuals", zorder=3)
        sd = v.std(ddof=1) if v.size > 1 else np.nan
        txt.append(f"{lab + ': ' if lab else ''}{v.mean():+.2f} / {sd:.2f}")
    if stats and txt:
        ax.text(0.03, 0.96, "mean / sd\n" + "\n".join(txt), transform=ax.transAxes, va="top",
                fontsize=st["fontsize"])
    ax.set(xlabel="z = residual / σ", ylabel="Density", xlim=(e[0], e[-1]))
    darkgrid(ax, **grid)
    ax.legend(loc="upper right")
    return ax
