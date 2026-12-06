"""Colour-blind-safe colormaps and categorical palettes, chosen for maps, catalogs, bars and lines.

Colormaps are registered with matplotlib as ``pitu.<name>`` (and ``pitu.<name>_r``) on import. Sequential and
point colormaps run light (low values) to dark (high values), except ``hawaii``. Sources and the reasons for
each choice are in ``palettes.json``.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

DATA = json.loads((Path(__file__).with_name("palettes.json")).read_text())
OTHER = DATA["other"]
GROUPS = ("sequential", "points", "diverging", "rainbow")
DEPTH_EDGES = (0, 20, 40, 70, 120, 200, 300, 700)
DASHES = ("-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5, 1, 1.5)), (0, (8, 2)), (0, (1, 1)))
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")


def _register():
    out = {}
    for g in GROUPS:
        for k, v in DATA[g].items():
            name = f"pitu.{k}"
            cm = LinearSegmentedColormap.from_list(name, v["colors"], N=256)
            cm.set_bad((0, 0, 0, 0))
            for c in (cm, cm.reversed()):
                if c.name not in matplotlib.colormaps:
                    matplotlib.colormaps.register(c)
            out[k] = g
    return out


NAMES = _register()


def colormaps(group=None):
    """Names of the packaged colormaps.

    Parameters
    ----------
    group : {"sequential", "points", "diverging", "rainbow"}, optional

    Returns
    -------
    list of str
        Registered names, ``pitu.<name>``.
    """
    if group is not None and group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    return [f"pitu.{k}" for k, g in NAMES.items() if group in (None, g)]


def palette(name, n=None, other=False):
    """Colours of a categorical palette.

    Parameters
    ----------
    name : str
        One of ``palettes()``.
    n : int, optional
        How many colours. More than the palette holds raises, since repeating colours breaks the encoding.
    other : bool
        Append the neutral grey used for "other"/unclassified.

    Returns
    -------
    list of str
        Hex colours.
    """
    if name not in DATA["categorical"]:
        raise ValueError(f"unknown palette {name!r}; available: {palettes()}")
    c = list(DATA["categorical"][name]["colors"])
    if n is not None:
        if n > len(c):
            raise ValueError(f"{name} has {len(c)} colours, {n} requested; merge classes or add markers/dashes")
        c = c[:n]
    return c + [OTHER] if other else c


def palettes():
    """Names of the categorical palettes."""
    return list(DATA["categorical"])


def source(name):
    """Where a colormap or palette comes from, for figure captions and citations."""
    k = name.removeprefix("pitu.").removesuffix("_r")
    for g in (*GROUPS, "categorical"):
        if k in DATA[g]:
            return DATA[g][k]["source"]
    raise ValueError(f"unknown colormap or palette {name!r}")


def centre_alpha(cmap, exp=1.2, floor=0.0):
    """Diverging colormap whose opacity grows away from the centre, so values near 0 show the basemap.

    Parameters
    ----------
    cmap : str or Colormap
    exp : float
        Shape of the ramp, ``|t| ** exp`` with ``t`` from -1 to 1.
    floor : float
        Opacity at the centre.

    Returns
    -------
    ListedColormap
    """
    cmap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    c = cmap(np.linspace(0, 1, 256))
    c[:, 3] = floor + (1 - floor) * np.abs(np.linspace(-1, 1, 256)) ** exp
    out = ListedColormap(c, name=f"{cmap.name}_centre")
    out.set_bad((0, 0, 0, 0))
    return out


def depth_classes(cmap="pitu.pt_coral", edges=DEPTH_EDGES):
    """Discrete colormap and norm for depth classes, for colour bars.

    Most events are shallow, so equal-width depth bins give most of a catalog one colour. These edges (km)
    separate crust, interface, intermediate depth and deep events, the last bin down to 700 km.

    Parameters
    ----------
    cmap : str or Colormap
    edges : sequence of float

    Returns
    -------
    (Colormap, BoundaryNorm)
    """
    from pituplots.style.cmaps import discrete_cmap

    return discrete_cmap(cmap, edges)


def depth_color(z, cmap="pitu.pt_coral", edges=DEPTH_EDGES, nodata=OTHER):
    """Colour of each depth by its class, as in ``depth_classes``.

    Parameters
    ----------
    z : float or array
        Depths in km, positive down.
    cmap : str or Colormap
    edges : sequence of float
        Class edges; depths beyond them take the first or last class.
    nodata : color
        For NaN depths.

    Returns
    -------
    array of str
        Hex colours, one per depth.
    """
    from matplotlib.colors import to_hex

    cm, norm = depth_classes(cmap, edges)
    z = np.atleast_1d(np.asarray(z, float))
    k = np.clip(np.searchsorted(np.asarray(edges, float), z, side="right") - 1, 0, len(edges) - 2)
    return np.where(np.isnan(z), to_hex(nodata, keep_alpha=False), [to_hex(cm(norm(edges[i]))) for i in k])


def cvd_distance(colors):
    """Smallest distance between two colours as a deuteranope sees them.

    Each colour goes through the Machado et al. (2009) deuteranopia matrix
    (severity 1) in linear RGB and then to CIELAB; the distance is CIE76
    Delta E. The packaged categorical palettes that claim colour-blind safety
    are at least 15 apart.

    Parameters
    ----------
    colors : sequence of color

    Returns
    -------
    float
    """
    from itertools import combinations

    from matplotlib.colors import to_rgb

    m = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])

    def lin(c):
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    out = []
    for c in colors:
        v = np.clip(m @ lin(np.array(to_rgb(c))), 0, 1)
        t = xyz @ v / np.array([0.95047, 1, 1.08883])
        f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
        out.append(np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])]))
    return float(min(np.linalg.norm(a - b) for a, b in combinations(out, 2)))
