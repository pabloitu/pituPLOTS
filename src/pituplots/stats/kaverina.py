import numpy as np
import pandas as pd

from pituplots.stats.catalogs import new_axes
from pituplots.stats.mech import PURE, frohlich, kaverina, plunges_of
from pituplots.style.defaults import resolve

CORNERS = {"Normal": (90, 0, 0), "Reverse": (0, 90, 0), "Strike-slip": (0, 0, 90)}
REGION = {"N": (52, 34, 18), "N-SS": (52, 18, 34), "SS-N": (34, 18, 52), "SS": (8, 5, 80), "SS-R": (18, 34, 52),
          "R-SS": (18, 52, 34), "R": (34, 52, 18)}


def outline(n=60):
    e = np.linspace(0, 90, n)
    out = []
    for i, j in ((1, 0), (0, 2), (2, 1)):
        pl = np.zeros((n, 3))
        pl[:, i], pl[:, j] = 90 - e, e
        out.append(pl)
    return np.vstack(out)


def bounds(n=60):
    g = np.linspace(0, np.pi / 2, n)
    out = []
    for i in range(3):
        pl = np.zeros((n, 3))
        pl[:, i] = PURE
        pl[:, [j for j in range(3) if j != i]] = np.degrees(np.arcsin(np.cos(np.radians(PURE)) * np.c_[np.cos(g),
                                                                                                          np.sin(g)]))
        out.append(pl)
    a = np.linspace(0, 45, n)
    c = np.degrees(np.arcsin(np.sqrt(np.clip(1 - 2 * np.sin(np.radians(a)) ** 2, 0, 1))))
    for i in range(3):
        pl = np.c_[a, a, a]
        pl[:, i] = c
        out.append(pl)
    return out


def plot_kaverina(data, ax=None, kind="kaverina", size=None, max_size=None, size_by=None, color=None, color_by=None,
                  colors=None, classes=True, labels=True, legend=True, figsize=None, **kw):
    """Mechanisms on the Kaverina diagram: their P, T and B plunges on the octant of the focal sphere.

    Parameters
    ----------
    data : Catalog, DataFrame or array
        Plunge columns ``pP``, ``pT``, ``pB``, else the mechanisms of
        ``stats.mech.mechanisms``; or an ``(n, 3)`` array of plunges.
    ax : Axes, optional
    kind : {"kaverina", "frohlich"}
        Equal-area projection about the octant centre (Kaverina et al.,
        1996), its edges bowed, or the straight-edged gnomonic triangle of
        Frohlich (1992).
    size, max_size : float, optional
        Marker area in points², and the largest one with ``size_by``.
    size_by : "mag" or array, optional
    color : color, optional
    color_by : str or array, optional
        Categories, one colour each from ``colors`` (list or dict), with a
        legend.
    colors : list or dict, optional
    classes : bool
        Draw the FMC class boundaries (Alvarez-Gomez, 2019): the pure classes
        above 67.5 degrees and the lines of two equal plunges.
    labels : bool or "classes"
        Name the corners; ``"classes"`` also names the seven classes.
    legend : bool
    figsize : tuple, optional
    **kw
        ``alpha``, ``edgecolor``, ``lw``, ``octant``, ``outline``,
        ``bounds``, ``fontsize``, ``label_color``. The rest passes to
        ``scatter``.

    Returns
    -------
    Axes
    """
    if kind not in ("kaverina", "frohlich"):
        raise ValueError(f"kind must be 'kaverina' or 'frohlich', not {kind!r}")
    if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] == 3:
        pl = np.asarray(data, float)
    else:
        pl = plunges_of(data)
    st = resolve("kaverina", **kw)
    fam = set(resolve("kaverina"))
    sc = {k: v for k, v in st.items() if k not in fam}
    proj = kaverina if kind == "kaverina" else frohlich
    ok = np.isfinite(pl).all(axis=1)
    if (pl[ok] < -1e-6).any() or (pl[ok] > 90 + 1e-6).any():
        raise ValueError("plunges must be in 0..90 degrees")

    ax = new_axes(ax, figsize or (5, 4.6))
    ax.set_aspect("equal")
    ax.axis("off")
    e = np.c_[proj(outline())]
    ax.fill(e[:, 0], e[:, 1], color=st["octant"], zorder=0, lw=0)
    ax.plot(np.r_[e[:, 0], e[0, 0]], np.r_[e[:, 1], e[0, 1]], color=st["outline"], lw=st["outline_lw"], zorder=1)
    if classes:
        for b in bounds():
            q = np.c_[proj(b)]
            ax.plot(q[:, 0], q[:, 1], color=st["bounds"], lw=st["bounds_lw"], zorder=1)
    if labels:
        for name, p in CORNERS.items():
            x, y = proj(np.array([p], float))
            top = name == "Strike-slip"
            ax.text(float(x[0]), float(y[0]) + (0.06 if top else -0.06), name, ha="center",
                    va="bottom" if top else "top", fontsize=st["fontsize"], color=st["label_color"])
    if labels == "classes":
        for name, p in REGION.items():
            x, y = proj(np.array([p], float))
            ax.text(float(x[0]), float(y[0]), name, ha="center", va="center", fontsize=st["fontsize"],
                    color=st["label_color"], zorder=1.5)

    s = np.full(len(pl), float(size or st["size"]))
    if size_by is not None:
        from pituplots.mechanisms import values

        v = values(data, "mag") if isinstance(size_by, str) and size_by == "mag" else np.asarray(size_by, float)
        if v is None or v.shape != (len(pl),):
            raise ValueError("size_by needs one value per mechanism")
        lo, hi = np.nanmin(v[ok]), np.nanmax(v[ok])
        s = s + np.clip((v - lo) / (hi - lo), 0, 1) ** 2 * ((max_size or st["max_size"]) - s) if hi > lo else s
    x, y = proj(pl[ok]) if ok.any() else (np.zeros(0), np.zeros(0))
    common = dict(alpha=st["alpha"], edgecolors=st["edgecolor"], linewidths=st["lw"], zorder=2, **sc)
    if color_by is None:
        ax.scatter(x, y, s=s[ok], color=color or st["color"], **common)
    else:
        from pituplots.mechanisms import table_column
        from pituplots.style.palettes import palette

        c = (np.asarray(table_column(data, color_by)) if isinstance(color_by, str) else np.asarray(color_by)).astype(str)
        if len(c) != len(pl):
            raise ValueError("color_by needs one value per mechanism")
        keys = list(pd.unique(c[ok]))
        pal = colors or palette(st["palette"], min(len(keys), 10)) * (len(keys) // 10 + 1)
        for k, key in enumerate(keys):
            m = c[ok] == key
            ax.scatter(x[m], y[m], s=s[ok][m], color=pal.get(key, "0.6") if isinstance(pal, dict) else pal[k],
                       label=key, **common)
        if legend:
            ax.legend(loc="upper left", fontsize=st["fontsize"], markerscale=1.5)
    ax.set_xlim(e[:, 0].min() - 0.15, e[:, 0].max() + 0.15)
    ax.set_ylim(e[:, 1].min() - 0.2, e[:, 1].max() + 0.2)
    return ax

