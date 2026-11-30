"""Double-couple geometry with numpy only: nodal planes, P/T/B axes and plunges, moment tensors, mechanism
classes and the Kagan angle. Vectors are north, east, down (Aki and Richards)."""
import numpy as np
import pandas as pd

FMC = ("N", "N-SS", "SS-N", "SS", "SS-R", "R-SS", "R")
PURE = 67.5
C35 = np.arcsin(1 / np.sqrt(3))


def vectors(strike, dip, rake):
    """Unit normal and slip vectors of nodal planes, ``(n, 3)`` each."""
    f, d, r = (np.radians(np.atleast_1d(np.asarray(a, float))) for a in (strike, dip, rake))
    n = np.stack([-np.sin(d) * np.sin(f), np.sin(d) * np.cos(f), -np.cos(d)], -1)
    s = np.stack([np.cos(r) * np.cos(f) + np.cos(d) * np.sin(r) * np.sin(f),
                  np.cos(r) * np.sin(f) - np.cos(d) * np.sin(r) * np.cos(f), -np.sin(d) * np.sin(r)], -1)
    return n, s


def plane(n, s):
    """Strike, dip and rake in degrees of the planes with normals ``n`` and slips ``s``."""
    n, s = np.atleast_2d(n).astype(float).copy(), np.atleast_2d(s).astype(float).copy()
    up = n[:, 2] > 0
    n[up], s[up] = -n[up], -s[up]
    dip = np.degrees(np.arccos(np.clip(-n[:, 2], -1, 1)))
    f = np.arctan2(-n[:, 0], n[:, 1])
    flat = np.hypot(n[:, 0], n[:, 1]) < 1e-9
    f = np.where(flat, np.arctan2(s[:, 1], s[:, 0]), f)
    rake = np.degrees(np.arctan2(-s[:, 2] / np.where(flat, 1, np.hypot(n[:, 0], n[:, 1])),
                                 s[:, 0] * np.cos(f) + s[:, 1] * np.sin(f)))
    return np.degrees(f) % 360, dip, rake


def axes(strike, dip, rake):
    """P, T and B unit vectors, ``(n, 3)`` each, pointing down."""
    n, s = vectors(strike, dip, rake)
    out = [(n - s) / np.sqrt(2), (n + s) / np.sqrt(2), np.cross(n, s)]
    return [np.where(v[:, 2:] < 0, -v, v) for v in out]


def plunges(strike, dip, rake):
    """Plunges in degrees of the P, T and B axes.

    Parameters
    ----------
    strike, dip, rake : float or array_like
        One nodal plane per mechanism, in degrees.

    Returns
    -------
    ndarray
        ``(n, 3)``: P, T, B.
    """
    return np.stack([np.degrees(np.arcsin(np.clip(v[:, 2], 0, 1))) for v in axes(strike, dip, rake)], -1)


def auxiliary(strike, dip, rake):
    """The other nodal plane: strike, dip and rake in degrees."""
    n, s = vectors(strike, dip, rake)
    return plane(s, n)


def tensor_ned(mrr, mtt, mpp, mrt, mrp, mtp):
    """Moment tensors from Harvard r, theta, phi components to north, east, down, ``(n, 3, 3)``."""
    rr, tt, pp, rt, rp, tp = (np.atleast_1d(np.asarray(a, float)) for a in (mrr, mtt, mpp, mrt, mrp, mtp))
    return np.stack([np.stack([tt, -tp, rt], -1), np.stack([-tp, pp, -rp], -1), np.stack([rt, -rp, rr], -1)], -2)


def from_tensor(mrr, mtt, mpp, mrt, mrp, mtp):
    """Best double couple of moment tensors (Harvard convention).

    Parameters
    ----------
    mrr, mtt, mpp, mrt, mrp, mtp : float or array_like
        Components in any common unit.

    Returns
    -------
    (strike, dip, rake)
        One nodal plane per tensor, the shallower-dipping one, in degrees.
    """
    m = tensor_ned(mrr, mtt, mpp, mrt, mrp, mtp)
    if not np.isfinite(m).all():
        raise ValueError("moment tensors with missing components")
    v = np.linalg.eigh(m)[1]
    p, t = v[..., 0], v[..., 2]
    a = plane((t + p) / np.sqrt(2), (t - p) / np.sqrt(2))
    b = plane((t - p) / np.sqrt(2), (t + p) / np.sqrt(2))
    k = a[1] <= b[1]
    return tuple(np.where(k, x, y) for x, y in zip(a, b))


def fmc_class(pl):
    """FMC class of each mechanism from its (P, T, B) plunges.

    A pure class (N, R, SS) where the largest plunge is 67.5 degrees or more,
    else named by the largest plunge and, where the B plunge is next, by
    strike-slip second (N-SS, R-SS) or first (SS-N, SS-R), after
    Alvarez-Gomez (2019).

    Parameters
    ----------
    pl : array_like
        ``(n, 3)`` plunges in degrees.

    Returns
    -------
    ndarray of str
    """
    p, t, b = np.atleast_2d(np.asarray(pl, float)).T
    big = np.argmax(np.c_[p, t, b], axis=1)
    top = np.max(np.c_[p, t, b], axis=1)
    out = np.where(big == 0, np.where((top < PURE) & (b > t), "N-SS", "N"),
                   np.where(big == 1, np.where((top < PURE) & (b > p), "R-SS", "R"),
                            np.where(top >= PURE, "SS", np.where(p > t, "SS-N", "SS-R"))))
    return out.astype(str)


def kagan(a, b):
    """Kagan angle in degrees between double couples, each given as (strike, dip, rake) of one plane.

    Parameters
    ----------
    a, b : array_like
        ``(3,)`` or ``(n, 3)``.

    Returns
    -------
    float or ndarray
    """
    def frame(m):
        m = np.atleast_2d(np.asarray(m, float))
        n, s = vectors(*m.T)
        t, p = (n + s) / np.sqrt(2), (n - s) / np.sqrt(2)
        return np.stack([t, p, np.cross(t, p)], -2)

    r = frame(b) @ np.swapaxes(frame(a), -1, -2)
    c = np.max([(np.einsum("...ii", np.diag(q) @ r) - 1) / 2 for q in ((1, 1, 1), (1, -1, -1), (-1, 1, -1),
                                                                        (-1, -1, 1))], axis=0)
    out = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return float(out[0]) if np.ndim(a) == 1 and np.ndim(b) == 1 else out


def representative(strike, dip, rake, weights=None):
    """Mechanism of a group: the best double couple of the summed unit tensors.

    Parameters
    ----------
    strike, dip, rake : array_like
    weights : array_like, optional

    Returns
    -------
    (float, float, float)
        Strike, dip and rake of the shallower-dipping plane.
    """
    n, s = vectors(strike, dip, rake)
    w = np.ones(len(n)) if weights is None else np.asarray(weights, float)
    m = np.einsum("i,ij,ik->jk", w, n, s)
    v = np.linalg.eigh(m + m.T)[1]
    p, t = v[:, 0], v[:, -1]
    a = [float(x[0]) for x in plane((t + p) / np.sqrt(2), (t - p) / np.sqrt(2))]
    b = [float(x[0]) for x in plane((t - p) / np.sqrt(2), (t + p) / np.sqrt(2))]
    return tuple(a if a[1] <= b[1] else b)


def kaverina(pl):
    """Kaverina et al. (1996) coordinates: equal-area projection of the (P, T, B) plunges about the octant centre."""
    p, t, b = np.radians(np.atleast_2d(np.asarray(pl, float))).T
    z = np.arctan2(np.sin(t), np.sin(p)) - np.pi / 4
    k = np.sqrt(2 / (1 + np.sin(C35) * np.sin(b) + np.cos(C35) * np.cos(b) * np.cos(z)))
    return k * np.cos(b) * np.sin(z), k * (np.cos(C35) * np.sin(b) - np.sin(C35) * np.cos(b) * np.cos(z))


def frohlich(pl):
    """Frohlich (1992) coordinates: gnomonic projection of the (P, T, B) plunges, a straight-edged triangle."""
    p, t, b = np.radians(np.atleast_2d(np.asarray(pl, float))).T
    z = np.arctan2(np.sin(t), np.sin(p)) - np.pi / 4
    den = np.sin(C35) * np.sin(b) + np.cos(C35) * np.cos(b) * np.cos(z)
    return np.cos(b) * np.sin(z) / den, (np.cos(C35) * np.sin(b) - np.sin(C35) * np.cos(b) * np.cos(z)) / den


ALIASES = {"strike": ("strike", "strike1"), "dip": ("dip", "dip1"), "rake": ("rake", "rake1"),
           "p": ("pp", "p_plunge", "plunge_p"), "t": ("pt", "t_plunge", "plunge_t"), "b": ("pb", "b_plunge", "plunge_b")}
TENSOR = ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp")


def table(data):
    if isinstance(data, pd.DataFrame):
        return {str(k).lower(): data[k].to_numpy() for k in data.columns}
    if hasattr(data, "extra"):
        return {str(k).lower(): np.asarray(v) for k, v in data.extra.items()}
    if isinstance(data, dict):
        return {str(k).lower(): np.asarray(v) for k, v in data.items()}
    raise TypeError(f"no mechanism columns in a {type(data).__name__}")


def pick(t, role):
    return next((t[k] for k in ALIASES[role] if k in t), None)


def mechanisms(data):
    """Strike, dip and rake of each mechanism, from nodal planes or moment tensors.

    Parameters
    ----------
    data : Catalog, DataFrame, dict or array
        Columns ``strike``/``dip``/``rake`` (or ``strike1``...), and
        ``mrr`` ... ``mtp`` for the rows without them; or an ``(n, 3)``
        array of strike, dip, rake.

    Returns
    -------
    ndarray
        ``(n, 3)``, NaN where a mechanism is missing.
    """
    if isinstance(data, np.ndarray) or isinstance(data, list):
        a = np.atleast_2d(np.asarray(data, float))
        if a.shape[1] != 3:
            raise ValueError(f"mechanisms have shape {a.shape}, expected (n, 3) strike, dip, rake")
        return a
    t = table(data)
    sdr = [pick(t, k) for k in ("strike", "dip", "rake")]
    have = all(x is not None for x in sdr)
    if not have and not all(k in t for k in TENSOR):
        raise ValueError("no strike, dip and rake (or strike1, dip1, rake1) or mrr ... mtp columns")
    out = np.c_[tuple(np.asarray(x, float) for x in sdr)] if have else np.full((len(next(iter(t.values()))), 3), np.nan)
    if all(k in t for k in TENSOR):
        m = np.c_[tuple(np.asarray(t[k], float) for k in TENSOR)]
        ok = ~np.isfinite(out).all(axis=1) & np.isfinite(m).all(axis=1) & (np.abs(m).sum(axis=1) > 0)
        if ok.any():
            out[ok] = np.c_[from_tensor(*m[ok].T)]
    return out


def plunges_of(data):
    """(P, T, B) plunges of each mechanism: from plunge columns (``pP``, ``pT``, ``pB``) if present, else from
    ``mechanisms(data)``. Returns ``(n, 3)``."""
    if not isinstance(data, (np.ndarray, list)):
        t = table(data)
        pl = [pick(t, k) for k in ("p", "t", "b")]
        if all(x is not None for x in pl):
            return np.c_[tuple(np.asarray(x, float) for x in pl)]
    m = mechanisms(data)
    out = np.full(m.shape, np.nan)
    ok = np.isfinite(m).all(axis=1)
    if ok.any():
        out[ok] = plunges(*m[ok].T)
    return out
