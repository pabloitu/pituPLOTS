import re
import warnings

import numpy as np
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from pituplots.errors import PituplotsWarning
from pituplots.io.oq import OQResults, wquantile
from pituplots.stats.catalogs import new_axes
from pituplots.style.axes import darkgrid
from pituplots.style.defaults import resolve


def site_index(oq, site):
    s = getattr(oq, "sites", oq)
    if isinstance(site, str):
        if s.names is None or site not in s.names:
            raise ValueError(f"no site named {site!r}")
        return int(np.flatnonzero(s.names == site)[0])
    if site is None:
        if s.lon.size > 1:
            raise ValueError(f"{s.lon.size} sites: choose one with site=index or site=(lon, lat)")
        return 0
    if np.ndim(site) == 0:
        if not -s.lon.size <= int(site) < s.lon.size:
            raise ValueError(f"site {site} out of range, {s.lon.size} sites")
        return int(site)
    lon, lat = site
    d = np.hypot((s.lon - lon + 180) % 360 - 180, s.lat - lat)
    return int(np.argmin(d))


def plot_curves(data, ax=None, imls=None, site=None, imt=None, weights=None, investigation_time=None, window=None,
                poes=(0.1, 0.02), envelope=(2.5, 97.5), branches=False, mean=True, mark_iml=False, label=None,
                color=None, figsize=None, **kw):
    """Hazard curves at a site: weighted mean, quantile envelope and branches, on log axes.

    Several calls on one axes compare models, each in the next colour.

    Parameters
    ----------
    data : OQResults or array
        A datastore, or curves ``(levels,)`` or ``(realizations, levels)`` of
        PoE in the investigation time.
    ax : Axes, optional
    imls : array, optional
        Levels, for array data.
    site : int, str or (lon, lat), optional
        Site of a datastore: index, name (``custom_site_id``) or nearest one.
    imt : str, optional
        IMT of a datastore; also the x label.
    weights : array, optional
        Realization weights; default the datastore's or equal.
    investigation_time : float, optional
        Of array data, in years.
    window : float, optional
        Plot PoE in this many years instead of the investigation time.
    poes : sequence of float or dict, optional
        Reference PoE lines, in the plotted window, labelled "10% in 50 yr",
        or ``{poe: label}``.
    envelope : (float, float) or None
        Weighted percentiles of the band.
    branches : bool
        Draw every realization.
    mean : bool
    mark_iml : bool
        Mark where the mean crosses each reference PoE and write the level.
    label, color : optional
    figsize : tuple, optional
    **kw
        ``lw``, ``envelope_alpha``, ``branch_lw``, ``branch_alpha``,
        ``poe_color``, ``poe_lw``, ``poe_ls``, ``poe_fontsize``, ``ylim``,
        ``xlim``, ``title``, and the ``darkgrid`` keywords. Other line
        keywords (``ls``, ``alpha``, ...) pass to the mean curve.

    Returns
    -------
    Axes
    """
    dg = resolve("darkgrid")
    grid = {k: kw.pop(k) for k in list(kw) if k in dg}
    st = resolve("curves", **kw)
    if isinstance(data, OQResults):
        imt, j = data.imt(imt)
        imls = data.imtls[imt]
        i = site_index(data, site)
        T = data.investigation_time
        if data.weights is not None:
            c = data.curves(imt)[i]
            w = data.weights if weights is None else np.asarray(weights, float)
        else:
            c, w = data.mean(imt)[i][None], np.ones(1)
            envelope, branches = None, False
    else:
        if imls is None:
            raise ValueError("array curves need imls")
        c = np.atleast_2d(np.asarray(data, float))
        T = investigation_time
        w = np.ones(c.shape[0]) if weights is None else np.asarray(weights, float)
    imls = np.asarray(imls, float)
    if c.shape[-1] != imls.size:
        raise ValueError(f"curves have {c.shape[-1]} levels, imls {imls.size}")
    if w.size != c.shape[0]:
        raise ValueError(f"{w.size} weights for {c.shape[0]} curves")
    w = w / w.sum()
    if window is not None:
        if T is None:
            raise ValueError("window needs the investigation time")
        c = 1 - (1 - c) ** (window / T)
    T = window or T

    fam = set(resolve("curves")) | {"xlim", "title"}
    line = {k: st.pop(k) for k in list(st) if k not in fam}
    ax = new_axes(ax, figsize)
    n = sum(1 for a in ax.lines if a.get_gid() == "curve")
    first = not any(a.get_gid() in ("curve", "poe") for a in ax.lines) and not ax.collections
    col = color or st["colors"][n % len(st["colors"])]
    pos = lambda y: np.where(y > 0, y, np.nan)  # noqa: E731
    if branches and c.shape[0] > 1:
        for y in c:
            ax.plot(imls, pos(y), color=col, lw=st["branch_lw"], alpha=st["branch_alpha"])
    if envelope is not None and c.shape[0] > 1:
        lo, hi = (wquantile(c[None], w, p / 100)[0] for p in envelope)
        ax.fill_between(imls, pos(lo), pos(hi), color=col, alpha=st["envelope_alpha"], lw=0,
                        label=f"{label + ', ' if label else ''}{envelope[0]:g}-{envelope[1]:g}%")
    m = w @ c
    if mean:
        ax.plot(imls, pos(m), color=col, lw=st["lw"], gid="curve",
                label=label or ("mean" if c.shape[0] > 1 else None), **line)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if first or "xlim" in kw:
        ax.set_xlim(st.get("xlim") or (imls[0], imls[-1]))
    if first or "ylim" in kw:
        ax.set_ylim(*st["ylim"])
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    labels = (poes if isinstance(poes, dict) else {p: f"{100 * p:g}% in {T:g} yr" for p in poes}) \
        if poes and T is not None else {}
    if first:
        for p, t in labels.items():
            ax.axhline(p, color=st["poe_color"], lw=st["poe_lw"], ls=st["poe_ls"], gid="poe")
            ax.text(0.02, p * 1.15, t, transform=tr, fontsize=st["poe_fontsize"], va="bottom")
    if mark_iml:
        from pituplots.io.oq import poe_at

        for p in labels:
            v = float(poe_at(m, imls, p))
            if v > 0:
                ax.plot(v, p, "o", color=col, ms=5, zorder=5)
                ax.annotate(f"{v:.2f} g", (v, p), xytext=(4, -4), textcoords="offset points", va="top",
                            fontsize=st["poe_fontsize"], color=col)
    if imt or not ax.get_xlabel():
        ax.set_xlabel(f"{imt or 'IML'} [g]")
    ax.set_ylabel(f"Probability of exceedance in {T:g} yr" if T else "Probability of exceedance")
    if st.get("title"):
        ax.set_title(st["title"])
    darkgrid(ax, **grid)
    hs = [h for h in ax.get_legend_handles_labels()[0]]
    if hs:
        ax.legend(loc="lower left")
    return ax


def period(imt):
    """Spectral period in s of an IMT name: 0 for PGA, T for SA(T)."""
    if imt == "PGA":
        return 0.0
    m = re.fullmatch(r"SA\(([0-9.]+(?:[eE][+-]?\d+)?)\)", imt)
    if not m:
        raise ValueError(f"{imt!r} has no spectral period: pass imts= with PGA and SA(T) only")
    return float(m.group(1))


def plot_uhs(data, ax=None, sites=None, poes=None, window=50, imts=None, labels=None, xscale="linear",
             figsize=None, **kw):
    """Uniform hazard spectra: the mean ground motion at fixed PoEs against period.

    Parameters
    ----------
    data : OQResults or (Sites, dict)
        A datastore, the spectra computed from its mean curves, or what
        ``read_csv`` returns for a UHS export.
    ax : Axes, optional
    sites : list, optional
        Sites by index, name or (lon, lat). Default all.
    poes : sequence of float, optional
        PoEs in ``window`` years for a datastore, default 10% and 2%; for a
        CSV some of the PoEs of its columns, default all of them.
    window : float, optional
        Years the PoEs of a datastore refer to; None for its investigation
        time. A CSV keeps the PoEs and investigation time of its columns.
    imts : list of str, optional
        PGA and SA(T) to use; default all.
    labels : list of str, optional
        One per site; default the site names or coordinates.
    xscale : {"linear", "log"}
        On a log axis PGA sits at ``pga_period`` and is labelled PGA.
    figsize : tuple, optional
    **kw
        ``colors``, ``lw``, ``poe_ls``, ``marker``, ``ms``, ``pga_period``,
        ``title``, and the ``darkgrid`` keywords.

    Returns
    -------
    Axes
    """
    dg = resolve("darkgrid")
    grid = {k: kw.pop(k) for k in list(kw) if k in dg}
    st = resolve("uhs", **kw)
    if xscale not in ("linear", "log"):
        raise ValueError(f"xscale must be 'linear' or 'log', not {xscale!r}")
    if isinstance(data, OQResults):
        names = list(data.imtls) if imts is None else list(imts)
        for k in names:
            data.imt(k)
        poes = (0.1, 0.02) if poes is None else poes
        T = window or data.investigation_time
        v = np.stack([np.reshape(data.maps(list(poes), imt=k, window=window).values, (-1, len(poes)))
                      for k in names], axis=-1)
        s, ps = data.sites, [float(p) for p in poes]
        top = np.array([data.imtls[k][-1] for k in names])
        if np.isclose(v, top).any():
            warnings.warn("some spectral values are the top level of their IMT: the hazard there is beyond the curve",
                          PituplotsWarning, stacklevel=2)
    elif isinstance(data, tuple) and len(data) == 2 and data[1].get("type") == "uhs":
        s, cols = data[0], data[1]["columns"]
        T = data[1].get("investigation_time")
        names = list(dict.fromkeys(k for k, _ in cols)) if imts is None else list(imts)
        have = sorted({p for _, p in cols}, reverse=True)
        ps = have if poes is None else [float(p) for p in poes]
        v = np.full((s.lon.size, len(ps), len(names)), np.nan)
        for j, (k, p) in enumerate(cols):
            if k in names and any(np.isclose(p, q, rtol=1e-4) for q in ps):
                i = [n for n, q in enumerate(ps) if np.isclose(p, q, rtol=1e-4)][0]
                v[:, i, names.index(k)] = s.values[:, j]
        for k in names:
            if k not in {c for c, _ in cols}:
                raise ValueError(f"no IMT {k!r} in the CSV, have {list(dict.fromkeys(c for c, _ in cols))}")
        for i, p in enumerate(ps):
            if np.isnan(v[:, i]).all():
                raise ValueError(f"no PoE {p:g} in the CSV, have {have}")
    else:
        raise TypeError("data must be an OQResults or the (Sites, meta) of a UHS CSV")
    x = np.array([period(k) for k in names])
    o = np.argsort(x)
    x, v, names = x[o], v[..., o], [names[n] for n in o]
    idx = list(range(s.lon.size)) if sites is None else [site_index(s, q) for q in sites]
    if labels is not None and len(labels) != len(idx):
        raise ValueError(f"{len(labels)} labels for {len(idx)} sites")
    if labels is None:
        labels = [str(s.names[i]) if s.names is not None else f"{s.lon[i]:.2f}, {s.lat[i]:.2f}" for i in idx]
    xp = np.where(x == 0, st["pga_period"], x) if xscale == "log" else x
    ax = new_axes(ax, figsize)
    cs, ls = st["colors"], st["poe_ls"]
    for a, i in enumerate(idx):
        for b, p in enumerate(ps):
            tag = f"{100 * p:g}% in {T:g} yr" if T else f"PoE {p:g}"
            lab = labels[a] if len(ps) == 1 else (f"{labels[a]}, {tag}" if len(idx) > 1 else tag)
            ax.plot(xp, v[i, b], color=cs[a % len(cs)], ls=ls[b % len(ls)], lw=st["lw"], marker=st["marker"],
                    ms=st["ms"], label=lab)
    ax.set_xscale(xscale)
    if xscale == "log" and (x == 0).any():
        t = [st["pga_period"]] + [q for q in (0.1, 1, 10) if xp.min() <= q <= xp.max() * 1.01]
        ax.set_xticks(t, ["PGA"] + [f"{q:g}" for q in t[1:]])
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Spectral acceleration (g)")
    if st.get("title"):
        ax.set_title(st["title"])
    elif len(ps) == 1 and T:
        ax.set_title(f"{100 * ps[0]:g}% in {T:g} yr")
    darkgrid(ax, **grid)
    ax.legend()
    return ax
