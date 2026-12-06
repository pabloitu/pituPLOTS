import numpy as np
import pandas as pd

from pituplots.stats.catalogs import new_axes
from pituplots.style.axes import darkgrid
from pituplots.style.defaults import resolve


def pair(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"x has {x.size} values and y {y.size}")
    return x, y


def plot_density(x, y, ax=None, gridsize=40, mincnt=1, points=True, log=False, colorbar=True, figsize=None, **kw):
    """Point density as hexagons over the points themselves, for dense scatters.

    Parameters
    ----------
    x, y : array_like
    ax : Axes, optional
    gridsize : int
        Hexagons across the x range.
    mincnt : int
        Hexagons with fewer points are left empty.
    points : bool
        Draw the points faintly underneath.
    log : bool
        Colour by log10 of the count.
    colorbar : bool
    figsize : tuple, optional
    **kw
        ``cmap``, ``alpha``, ``point_color``, ``point_size``,
        ``point_alpha``, ``clabel``, and the ``darkgrid`` keywords. The rest
        passes to ``hexbin``.

    Returns
    -------
    Axes
    """
    dg = resolve("darkgrid")
    grid = {k: kw.pop(k) for k in list(kw) if k in dg}
    st = resolve("density", **kw)
    fam = set(resolve("density"))
    hx = {k: v for k, v in st.items() if k not in fam}
    x, y = pair(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        raise ValueError("no finite points")
    ax = new_axes(ax, figsize)
    if points:
        ax.scatter(x[ok], y[ok], s=st["point_size"], color=st["point_color"], alpha=st["point_alpha"], lw=0,
                   rasterized=ok.sum() > 2000, zorder=1)
    h = ax.hexbin(x[ok], y[ok], gridsize=gridsize, mincnt=mincnt, cmap=st["cmap"], alpha=st["alpha"],
                  bins="log" if log else None, zorder=2, **hx)
    if colorbar:
        ax.figure.colorbar(h, ax=ax, label=st["clabel"] + (" (log)" if log else ""))
    darkgrid(ax, **grid)
    return ax


def plot_joint(x, y, by=None, ax=None, bins=30, colors=None, labels=None, size=8, alpha=0.6, figsize=None, **kw):
    """Scatter with the distribution of each variable as step histograms along its axis.

    Parameters
    ----------
    x, y : array_like
    by : array_like, optional
        Group of each point: one colour and one outline per group.
    ax : Axes, optional
        The scatter axes; the histograms go above and to the right of it.
    bins : int or sequence
        Of both histograms.
    colors : list or dict, optional
    labels : dict, optional
        Legend names of the groups.
    size, alpha : float
        Of the points.
    figsize : tuple, optional
    **kw
        ``edgecolor``, ``lw``, ``margin``, and the ``darkgrid`` keywords. The
        rest passes to ``scatter``.

    Returns
    -------
    Axes
        The scatter; the histograms are its ``child_axes``.
    """
    dg = resolve("darkgrid")
    grid = {k: kw.pop(k) for k in list(kw) if k in dg}
    st = resolve("joint", **kw)
    fam = set(resolve("joint"))
    sc = {k: v for k, v in st.items() if k not in fam}
    x, y = pair(x, y)
    g = np.full(x.size, "") if by is None else np.asarray(by).astype(str)
    if g.shape != x.shape:
        raise ValueError(f"by has {g.size} values for {x.size} points")
    ok = np.isfinite(x) & np.isfinite(y)
    ex = np.histogram_bin_edges(x[ok], bins) if np.ndim(bins) == 0 else np.asarray(bins, float)
    ey = np.histogram_bin_edges(y[ok], bins) if np.ndim(bins) == 0 else np.asarray(bins, float)
    ax = new_axes(ax, figsize or (6, 6))
    m = st["margin"]
    top = ax.inset_axes([0, 1.02, 1, m], sharex=ax)
    right = ax.inset_axes([1.02, 0, m, 1], sharey=ax)
    cs = colors or st["colors"]
    for i, k in enumerate(pd.unique(g)):
        s = (g == k) & ok
        c = cs.get(k, "0.4") if isinstance(cs, dict) else cs[i % len(cs)]
        lab = (labels or {}).get(k, k) or None
        ax.scatter(x[s], y[s], s=size, color=c, alpha=alpha, edgecolors=st["edgecolor"], linewidths=0.3, label=lab,
                   zorder=2, **sc)
        top.hist(x[s], bins=ex, histtype="step", color=c, lw=st["lw"])
        right.hist(y[s], bins=ey, histtype="step", color=c, lw=st["lw"], orientation="horizontal")
    top.tick_params(labelbottom=False)
    right.tick_params(labelleft=False)
    for a in (ax, top, right):
        darkgrid(a, **grid)
    if by is not None:
        ax.legend(loc="best")
    return ax
