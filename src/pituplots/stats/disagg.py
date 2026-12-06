import matplotlib
import numpy as np
from matplotlib.patches import Patch

from pituplots.io.disagg import Disagg, poe_index
from pituplots.stats.catalogs import new_axes
from pituplots.style.axes import darkgrid
from pituplots.style.defaults import resolve


def tag(d, j):
    rp = d.return_periods
    return f"{rp[j]:.0f} yr" if rp is not None else f"PoE {d.poes[j]:g}"


def trt_colors(d, st, colors=None):
    c = colors or st["trt_colors"]
    if isinstance(c, dict):
        return [c.get(t, "0.6") for t in d.trt]
    return [c[k % len(c)] for k in range(len(d.trt))]


def eps_colors(st, n):
    cm = matplotlib.colormaps[st["eps_cmap"]]
    return [cm(0.5)] if n == 1 else [cm(k / (n - 1)) for k in range(n)]


def split(kw):
    dg = resolve("darkgrid")
    return {k: kw.pop(k) for k in list(kw) if k in dg}, resolve("disagg", **kw)


def plot_disagg_mr(d, ax=None, site=None, poe=None, kind="bars3d", by_eps=False, margins=True, stats=True,
                   colorbar=True, title=True, figsize=None, **kw):
    """Magnitude-distance disaggregation at one site and PoE.

    Parameters
    ----------
    d : Disagg
        An output with magnitude and distance, such as ``Mag_Dist_Eps``.
    ax : Axes, optional
        A 3D axes for ``kind="bars3d"``.
    site : int, str or (lon, lat), optional
        Needed when ``d`` has several sites.
    poe : float or int, optional
        Needed when ``d`` has several PoEs.
    kind : {"bars3d", "heatmap"}
        Bars on the M-R plane stacked by epsilon, or the M-R contributions
        summed over epsilon as cells.
    by_eps : bool
        Heatmap only: one panel per epsilon bin on a shared scale. Makes its
        own figure and returns an array of axes.
    margins : bool
        Heatmap only: the magnitude margin, stacked by epsilon, above, and the
        distance margin on the right.
    stats : bool
        Write the mean magnitude, distance and epsilon.
    colorbar, title : bool
    figsize : tuple, optional
    **kw
        ``cmap``, ``eps_cmap``, ``width``, ``margin_color``, ``elev``,
        ``azim``, ``fontsize``, and the ``darkgrid`` keywords for the margins.

    Returns
    -------
    Axes, or an array of them with ``by_eps``
    """
    grid, st = split(kw)
    if kind not in ("bars3d", "heatmap"):
        raise ValueError(f"kind must be 'bars3d' or 'heatmap', not {kind!r}")
    if not isinstance(d, Disagg):
        raise TypeError("d must be a Disagg, from read_disagg")
    if d.mag.size < 2 or d.dist.size < 2 or not {"Mag", "Dist"} <= set(d.kind.split("_")):
        raise ValueError(f"{d.kind} has no magnitude-distance bins")
    i, j = d.index(site, poe)
    p = d.pct(i, j).sum(axis=0)
    if not p.any():
        raise ValueError(f"no contribution at site {d.label(i)}, {tag(d, j)}")
    ne = p.shape[2]
    cols = eps_colors(st, ne)
    w = st["width"]
    mc, rc = (d.mag[1:] + d.mag[:-1]) / 2, (d.dist[1:] + d.dist[:-1]) / 2
    dm, dr = np.diff(d.mag), np.diff(d.dist)
    head = f"{d.label(i)}: {d.imt}"
    if d.iml is not None and np.isfinite(d.iml[i, j]):
        head += f" = {d.iml[i, j]:.3g} g"
    head += f", {tag(d, j)}"
    mean = d.means(i, j)
    note = f"mean M {mean['mag']:.2f}\nmean R {mean['dist']:.0f} km\nmean ε {mean['eps']:+.2f}"
    eps_lab = [f"{a:+.2f} to {b:+.2f}" for a, b in zip(d.eps[:-1], d.eps[1:])]

    if kind == "bars3d":
        if by_eps:
            raise ValueError("by_eps is for kind='heatmap'")
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.figure(figsize=figsize or (8, 6.5)).add_subplot(projection="3d")
        elif ax.name != "3d":
            raise ValueError("kind='bars3d' needs a 3D axes: add_subplot(projection='3d')")
        M, R = np.meshgrid(d.mag[:-1], d.dist[:-1], indexing="ij")
        W, D = np.meshgrid(dm, dr, indexing="ij")
        z = np.zeros(M.shape)
        for k, c in enumerate(cols):
            h = p[:, :, k]
            m = h > 0
            if m.any():
                ax.bar3d(M[m] + W[m] * (1 - w) / 2, R[m] + D[m] * (1 - w) / 2, z[m], W[m] * w, D[m] * w, h[m],
                         color=c, shade=True)
            z = z + h
        ax.set_xlabel("Magnitude")
        ax.set_ylabel("Distance (km)")
        ax.set_zlabel("Contribution (%)")
        ax.set_xlim(d.mag[0], d.mag[-1])
        ax.set_ylim(d.dist[0], d.dist[-1])
        ax.view_init(st["elev"], st["azim"])
        if ne > 1:
            ax.legend(handles=[Patch(color=c, label=t) for c, t in zip(cols, eps_lab)], title="ε",
                      loc="upper left", bbox_to_anchor=(1.12, 0.9), fontsize=st["fontsize"],
                      title_fontsize=st["fontsize"])
        if stats:
            ax.text2D(0.02, 0.98, note, transform=ax.transAxes, va="top", fontsize=st["fontsize"])
        if title:
            ax.set_title(head)
        return ax

    q = p.sum(axis=2)
    if by_eps:
        if ax is not None:
            raise ValueError("by_eps makes its own figure: leave ax out")
        import matplotlib.pyplot as plt

        nc = min(4, ne)
        nr = -(-ne // nc)
        fig, axs = plt.subplots(nr, nc, figsize=figsize or (3.2 * nc, 2.8 * nr + 0.8), sharex=True, sharey=True,
                                layout="constrained", squeeze=False)
        top = float(p.max())
        for k, a in enumerate(axs.flat):
            if k >= ne:
                a.axis("off")
                continue
            im = a.pcolormesh(d.mag, d.dist, np.ma.masked_equal(p[:, :, k].T, 0), cmap=st["cmap"], vmin=0, vmax=top)
            a.set_title(f"ε {eps_lab[k]}", fontsize=st["fontsize"])
        for a in axs[-1]:
            a.set_xlabel("Magnitude")
        for a in axs[:, 0]:
            a.set_ylabel("Distance (km)")
        if colorbar:
            fig.colorbar(im, ax=axs, label="Contribution (%)", shrink=0.8)
        if title:
            fig.suptitle(head)
        return axs

    ax = new_axes(ax, figsize or (7.5, 6.5))
    im = ax.pcolormesh(d.mag, d.dist, np.ma.masked_equal(q.T, 0), cmap=st["cmap"], vmin=0)
    ax.set_xlim(d.mag[0], d.mag[-1])
    ax.set_ylim(d.dist[0], d.dist[-1])
    ax.set_xlabel("Magnitude")
    ax.set_ylabel("Distance (km)")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, location="bottom", label="Contribution (%)", shrink=0.8, pad=0.06)
    top = ax
    if margins:
        top = ax.inset_axes([0, 1.04, 1, 0.34], sharex=ax)
        b = np.zeros(mc.size)
        for k, c in enumerate(cols):
            top.bar(mc, p[:, :, k].sum(axis=1), dm * w, bottom=b, color=c, label=eps_lab[k] if ne > 1 else None)
            b += p[:, :, k].sum(axis=1)
        top.set_ylabel("%")
        top.tick_params(labelbottom=False)
        right = ax.inset_axes([1.04, 0, 0.3, 1], sharey=ax)
        right.barh(rc, q.sum(axis=0), dr * w, color=st["margin_color"])
        right.set_xlabel("%")
        right.tick_params(labelleft=False)
        for a in (top, right):
            darkgrid(a, **grid)
        if ne > 1:
            top.legend(title="ε", loc="upper left", bbox_to_anchor=(1.38, 1.0), fontsize=st["fontsize"],
                       title_fontsize=st["fontsize"], frameon=False)
    if stats:
        x, y, va, ha = (1.06, 1.06, "bottom", "left") if margins else (0.98, 0.98, "top", "right")
        ax.text(x, y, note, transform=ax.transAxes, va=va, ha=ha, fontsize=st["fontsize"])
    if title:
        top.set_title(head)
    return ax


def plot_disagg_trt(d, ax=None, poe=None, sites=None, labels=None, colors=None, annotate=True, figsize=None, **kw):
    """Share of each tectonic region in the hazard at every site, side by side per PoE.

    Parameters
    ----------
    d : Disagg
        An output with ``TRT``, such as ``TRT_Mag_Dist``.
    ax : Axes, optional
    poe : float, int or list, optional
        Default all PoEs, one bar each per site.
    sites : list, optional
        Sites to show, by index, name or (lon, lat). Default all.
    labels : list of str, optional
        One per site shown; default the site names or coordinates.
    colors : list or dict, optional
        Per region, in the order of ``d.trt`` or by name.
    annotate : bool
        Write shares of 10% or more on the bars.
    figsize : tuple, optional
    **kw
        ``trt_colors``, ``poe_alpha``, ``width``, ``fontsize``, and the
        ``darkgrid`` keywords.

    Returns
    -------
    Axes
    """
    grid, st = split(kw)
    if not d.has_trt:
        raise ValueError(f"{d.kind} has no tectonic regions: read a TRT_* output")
    idx = list(range(d.sites.lon.size)) if sites is None else [d.index(s, 0)[0] for s in sites]
    js = list(range(len(d.poes))) if poe is None else [poe_index(d.poes, p) for p in np.atleast_1d(poe)]
    if labels is not None and len(labels) != len(idx):
        raise ValueError(f"{len(labels)} labels for {len(idx)} sites")
    labels = labels or [d.label(i) for i in idx]
    v = d.values[np.ix_(idx, js)].sum(axis=(3, 4, 5))
    t = v.sum(axis=2, keepdims=True)
    v = np.divide(100 * v, t, out=np.zeros_like(v), where=t > 0)
    tc = trt_colors(d, st, colors)
    ax = new_axes(ax, figsize or (8, 0.45 * len(idx) * len(js) + 1.8))
    n = len(js)
    h = st["width"] / n
    y = np.arange(len(idx))
    for jj, j in enumerate(js):
        yy = y + (jj - (n - 1) / 2) * h
        left = np.zeros(len(idx))
        a = st["poe_alpha"][jj % len(st["poe_alpha"])]
        for k, name in enumerate(d.trt):
            ax.barh(yy, v[:, jj, k], h * 0.92, left=left, color=tc[k], alpha=a, label=name if jj == 0 else None,
                    hatch=st["hatches"][k % len(st["hatches"])] if st["hatches"] else None)
            if annotate:
                for y0, x0, s in zip(yy, left, v[:, jj, k]):
                    if s >= 10:
                        ax.text(x0 + s / 2, y0, f"{s:.0f}", ha="center", va="center", fontsize=st["fontsize"])
            left += v[:, jj, k]
        if n > 1:
            for y0, ok in zip(yy, t[:, jj, 0] > 0):
                if ok:
                    ax.text(101, y0, tag(d, j), va="center", fontsize=st["fontsize"], clip_on=False)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(idx) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Contribution (%)")
    darkgrid(ax, **grid)
    ax.grid(False, axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(d.trt), frameon=False, fontsize=st["fontsize"],
              title=tag(d, js[0]) if n == 1 else None)
    return ax


def plot_disagg_eps(d, ax=None, site=None, poe=None, by_trt=True, truncation=None, colors=None, figsize=None,
                    **kw):
    """Epsilon distribution of the hazard at one site, stacked by tectonic region.

    Parameters
    ----------
    d : Disagg
        An output with ``Eps``, such as ``Mag_Dist_Eps`` or ``TRT_Mag_Dist_Eps``.
    ax : Axes, optional
    site : int, str or (lon, lat), optional
        Needed when ``d`` has several sites.
    poe : float, int or list, optional
        Default all PoEs, side by side.
    by_trt : bool
        Stack by region when ``d`` has them.
    truncation : float, optional
        Dashed lines at plus and minus this; default the datastore's
        ``truncation_level``, none if unknown or 0.
    colors : list or dict, optional
        Per region, or per PoE without regions.
    figsize : tuple, optional
    **kw
        ``trt_colors``, ``poe_colors``, ``poe_alpha``, ``width``,
        ``truncation_color``, ``truncation_ls``, ``truncation_lw``,
        ``fontsize``, and the ``darkgrid`` keywords.

    Returns
    -------
    Axes
    """
    grid, st = split(kw)
    if "Eps" not in d.kind.split("_"):
        raise ValueError(f"{d.kind} has no epsilon bins")
    i = d.index(site, 0)[0]
    js = list(range(len(d.poes))) if poe is None else [poe_index(d.poes, p) for p in np.atleast_1d(poe)]
    ce, de = (d.eps[1:] + d.eps[:-1]) / 2, np.diff(d.eps)
    stack = by_trt and d.has_trt
    tc = trt_colors(d, st, colors) if stack else None
    pc = colors or st["poe_colors"]
    ax = new_axes(ax, figsize or (6, 4))
    n = len(js)
    w = st["width"] / n
    for jj, j in enumerate(js):
        v = d.values[i, j].sum(axis=(1, 2))
        t = v.sum()
        if t <= 0:
            continue
        v = 100 * v / t
        x = ce + (jj - (n - 1) / 2) * de * w
        if not stack:
            ax.bar(x, v.sum(axis=0), de * w * 0.92, color=pc[jj % len(pc)], label=tag(d, j))
            continue
        a = st["poe_alpha"][jj % len(st["poe_alpha"])]
        b = np.zeros(ce.size)
        for k, name in enumerate(d.trt):
            ax.bar(x, v[k], de * w * 0.92, bottom=b, color=tc[k], alpha=a, edgecolor="white", lw=0.3,
                   label=name if jj == 0 else None,
                   hatch=st["hatches"][k % len(st["hatches"])] if st["hatches"] else None)
            b += v[k]
    tr = d.truncation if truncation is None else truncation
    if tr:
        for s in (-tr, tr):
            ax.axvline(s, color=st["truncation_color"], ls=st["truncation_ls"], lw=st["truncation_lw"])
    ax.set_xlim(min(d.eps[0], -(tr or 0)) - 0.2, max(d.eps[-1], tr or 0) + 0.2)
    ax.set_xlabel("ε")
    ax.set_ylabel("Contribution (%)")
    darkgrid(ax, **grid)
    if ax.get_legend_handles_labels()[0]:
        ttl = "left to right: " + ", ".join(tag(d, j) for j in js) if stack and n > 1 else None
        ax.legend(loc="upper left", fontsize=st["fontsize"], title=ttl, title_fontsize=st["fontsize"])
    ax.set_title(f"{d.label(i)}" + (f", {tag(d, js[0])}" if n == 1 else ""))
    return ax
