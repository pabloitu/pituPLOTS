import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform

from pituplots.style.defaults import ZORDER, resolve

CIRCLE = Path.circle((0, 0), 0.5)
RHO, PHI = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 2 * np.pi, 97), indexing="ij")


def frame(view, azimuth):
    if view == "map":
        return np.array([0, 1, 0.0]), np.array([1, 0, 0.0]), np.array([0, 0, 1.0])
    a = np.radians(azimuth)
    u, up = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, -1.0])
    return u, up, -np.cross(u, up)


def beach_path(strike, dip, rake, view="map", azimuth=0.0):
    """Compressional quadrants of a double couple as a path in a circle of diameter 1.

    Parameters
    ----------
    strike, dip, rake : float
        One nodal plane, in degrees.
    view : {"map", "section"}
        Lower hemisphere seen from above, or the far hemisphere seen across a
        vertical section with horizontal axis along ``azimuth``.
    azimuth : float
        Of the section, in degrees from north.

    Returns
    -------
    Path
        Equal-area projection; empty for a missing mechanism.
    """
    import contourpy

    from pituplots.stats.mech import vectors

    if not np.isfinite([strike, dip, rake]).all():
        return Path(np.zeros((0, 2)))
    n, s = (v[0] for v in vectors(strike, dip, rake))
    a, b, w = frame(view, azimuth)
    th = 2 * np.arcsin(np.clip(RHO / np.sqrt(2), 0, 1))
    v = (np.sin(th)[..., None] * (np.cos(PHI)[..., None] * a + np.sin(PHI)[..., None] * b) +
         np.cos(th)[..., None] * w)
    g = (v @ n) * (v @ s)
    x, y = 0.5 * RHO * np.cos(PHI), 0.5 * RHO * np.sin(PHI)
    pts, codes = contourpy.contour_generator(x, y, g, fill_type="OuterCode").filled(0, np.inf)
    if not pts:
        return Path(np.zeros((0, 2)))
    return Path(np.concatenate(pts), np.concatenate(codes))


def plot_mechanisms(data, ax=None, profile=None, xy=None, size=None, max_size=None, size_by=None, color=None,
                    color_by=None, colors=None, cmap=None, **kw):
    """Beach balls of double couples on a map, a section or any axes, without obspy.

    Parameters
    ----------
    data : Catalog, DataFrame or array
        Mechanisms as in ``stats.mech.mechanisms``: strike, dip and rake (or
        ``strike1`` ...), or moment tensors ``mrr`` ... ``mtp``. Positions are
        ``lon``/``lat`` (and ``depth`` for a section) unless ``xy`` is given.
    ax : Axes, optional
        A map is made for lon/lat positions when missing.
    profile : Profile, optional
        Draw on a section: distance along the profile and depth, events
        within ``width / 2`` of it, seen across the section.
    xy : (array, array), optional
        Positions in the data coordinates of ``ax``, as for a table of
        mechanisms.
    size : float or array, optional
        Diameter in points, or one per mechanism.
    max_size : float, optional
        Largest diameter with ``size_by``.
    size_by : "mag" or array, optional
        Scale diameters linearly from ``size`` to ``max_size``.
    color : color, optional
        Of the compressional quadrants.
    color_by : str or array, optional
        A column, or one value per event: categories take ``colors`` (a list
        or dict), numbers take ``cmap``.
    colors : list or dict, optional
    cmap : str, optional
    **kw
        ``edgecolor``, ``lw``, ``alpha``, ``background``, ``zorder``, and the
        map keywords of ``make_map`` when ``ax`` is missing.

    Returns
    -------
    Axes
    """
    from pituplots.maps import get_ax
    from pituplots.stats.mech import mechanisms

    m = mechanisms(data)
    st = resolve("mechanisms", **{k: v for k, v in kw.items() if k in resolve("mechanisms")})
    mk = {k: v for k, v in kw.items() if k not in st}

    if mk and (xy is not None or profile is not None):
        raise ValueError(f"unknown keywords {sorted(mk)}")
    view, az = "map", 0.0
    if xy is not None:
        x, y = (np.asarray(a, float) for a in xy)
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.figure().add_subplot()
            ax.set_xlim(x.min() - 1, x.max() + 1)
            ax.set_ylim(y.min() - 1, y.max() + 1)
        keep = np.ones(len(m), bool)
    elif profile is not None:
        from pituplots.sections import project

        if ax is None:
            raise ValueError("a section needs ax, as from plot_section")
        x, y0 = project(values(data, "lon"), values(data, "lat"), profile)
        y = values(data, "depth")
        keep = (np.abs(y0) <= profile.width / 2) & (x >= profile.x_range[0]) & (x <= profile.x_range[1])
        view, az = "section", profile.azimuth
    else:
        lon, lat = values(data, "lon"), values(data, "lat")
        if lon is None or lat is None:
            raise ValueError("no lon/lat: pass xy= or a Catalog with positions")
        ax = get_ax((lon, lat), ax, mk)
        if mk:
            raise ValueError(f"unknown keywords {sorted(mk)}")
        x, y = lon, lat
        keep = np.ones(len(m), bool)
    if len(x) != len(m):
        raise ValueError(f"{len(x)} positions for {len(m)} mechanisms")
    keep &= np.isfinite(m).all(axis=1) & np.isfinite(x) & np.isfinite(y)

    d = np.broadcast_to(np.asarray(st["size"] if size is None else size, float), (len(m),)).copy()
    if size_by is not None:
        v = values(data, "mag") if isinstance(size_by, str) and size_by == "mag" else np.asarray(size_by, float)
        if v is None or len(v) != len(m):
            raise ValueError("size_by needs one value per mechanism")
        lo, hi = np.nanmin(v[keep]) if keep.any() else 0, np.nanmax(v[keep]) if keep.any() else 1
        t = np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros(len(v))
        d = d + t * ((max_size or st["max_size"]) - d)

    fc = np.array([color or st["color"]] * len(m), dtype=object)
    if color_by is not None:
        import matplotlib

        c = (np.asarray(table_column(data, color_by)) if isinstance(color_by, str) else np.asarray(color_by))
        if len(c) != len(m):
            raise ValueError("color_by needs one value per mechanism")
        if c.dtype.kind in "fiu":
            cm = matplotlib.colormaps[cmap or st["cmap"]]
            ok = np.isfinite(c.astype(float))
            lo, hi = np.nanmin(c[ok]), np.nanmax(c[ok])
            fc = np.array([cm((q - lo) / (hi - lo) if hi > lo else 0.5) for q in c.astype(float)], dtype=object)
        else:
            from pituplots.style.palettes import palette

            keys = list(pd.unique(c.astype(str)))
            pal = colors or palette(st["palette"], min(len(keys), 10)) * (len(keys) // 10 + 1)
            fc = np.array([pal.get(k, "0.6") if isinstance(pal, dict) else pal[keys.index(k)] for k in c.astype(str)],
                          dtype=object)

    i = np.flatnonzero(keep)
    if not i.size:
        return ax
    paths = [beach_path(*m[k], view=view, azimuth=az) for k in i]
    off = np.c_[x[i], y[i]]
    tr = ax.transData
    if hasattr(ax, "projection") and profile is None and xy is None:
        import cartopy.crs as ccrs

        tr = ccrs.PlateCarree()._as_mpl_transform(ax)
    z = st.get("zorder", ZORDER["catalogs"])
    common = dict(sizes=d[i] ** 2, offsets=off, offset_transform=tr, transform=IdentityTransform(), zorder=z)
    ax.add_collection(PathCollection([CIRCLE] * i.size, facecolors=st["background"], edgecolors="none",
                                     alpha=st["alpha"], **common), autolim=False)
    ax.add_collection(PathCollection(paths, facecolors=list(fc[i]), edgecolors="none", alpha=st["alpha"],
                                     **{**common, "zorder": z + 0.01}), autolim=False)
    ax.add_collection(PathCollection([CIRCLE] * i.size, facecolors="none", edgecolors=st["edgecolor"],
                                     linewidths=st["lw"], **{**common, "zorder": z + 0.02}), autolim=False)
    return ax


def table_column(data, name):
    if isinstance(data, pd.DataFrame):
        return data[name].to_numpy()
    if hasattr(data, "extra") and name in data.extra:
        return np.asarray(data.extra[name])
    v = getattr(data, name, None)
    if v is None:
        raise ValueError(f"no column {name!r}")
    return np.asarray(v)


def values(data, name):
    """Float column ``lon``, ``lat``, ``depth`` or ``mag`` of a Catalog or DataFrame; None if absent."""
    if isinstance(data, pd.DataFrame):
        from pituplots.io.containers import find_column

        try:
            return find_column(data, name).to_numpy(float)
        except ValueError:
            return None
    v = getattr(data, name, None)
    return None if v is None else np.asarray(v, float)
