import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pituplots.errors import need
from pituplots.io.containers import Sites
from pituplots.io.oq import text

DIMS = ("TRT", "Mag", "Dist", "Eps")
KINDS = ("Mag", "Dist", "Eps", "Mag_Dist", "Mag_Eps", "Dist_Eps", "Mag_Dist_Eps", "TRT", "TRT_Mag", "TRT_Dist",
         "TRT_Eps", "TRT_Mag_Dist", "TRT_Mag_Eps", "TRT_Dist_Eps", "TRT_Mag_Dist_Eps")


@dataclass(eq=False)
class Disagg:
    """Mean disaggregation of one output at several sites and PoEs.

    ``values`` is ``(sites, poes, trt, mag, dist, eps)``; a dimension the
    output does not have is one bin wide (``trt`` is then ``("all",)``).
    Values are the contributions to the PoE as OpenQuake stores them.
    """

    values: np.ndarray
    mag: np.ndarray
    dist: np.ndarray
    eps: np.ndarray
    trt: tuple
    sites: Sites
    poes: np.ndarray
    imt: str
    iml: np.ndarray | None = None
    investigation_time: float | None = None
    truncation: float | None = None
    kind: str = "Mag_Dist_Eps"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.values = np.asarray(self.values, float)
        n = (self.sites.lon.size, len(self.poes), len(self.trt), len(self.mag) - 1, len(self.dist) - 1,
             len(self.eps) - 1)
        if self.values.shape != n:
            raise ValueError(f"values have shape {self.values.shape}, the bins give {n}")

    @property
    def has_trt(self):
        return "TRT" in self.kind.split("_")

    @property
    def return_periods(self):
        if self.investigation_time is None:
            return None
        return -self.investigation_time / np.log1p(-np.asarray(self.poes, float))

    def index(self, site=None, poe=None):
        """Site and PoE indices: site by index, name or nearest (lon, lat), PoE by value or index."""
        s = self.sites
        if site is None:
            if s.lon.size > 1:
                raise ValueError(f"{s.lon.size} sites: choose one with site=index, name or (lon, lat)")
            i = 0
        elif isinstance(site, str):
            if s.names is None or site not in list(s.names):
                raise ValueError(f"no site named {site!r}")
            i = list(s.names).index(site)
        elif np.ndim(site) == 0:
            i = int(site)
            if not -s.lon.size <= i < s.lon.size:
                raise ValueError(f"site {i} out of range, {s.lon.size} sites")
        else:
            i = int(np.argmin(np.hypot((s.lon - site[0] + 180) % 360 - 180, s.lat - site[1])))
        if poe is None:
            if len(self.poes) > 1:
                raise ValueError(f"{len(self.poes)} PoEs: choose one of {list(self.poes)}")
            return i, 0
        return i, poe_index(self.poes, poe)

    def pct(self, site=None, poe=None):
        """Contributions in percent of their sum, ``(trt, mag, dist, eps)``."""
        i, j = self.index(site, poe)
        v = self.values[i, j]
        t = v.sum()
        return 100 * v / t if t > 0 else np.zeros_like(v)

    def means(self, site=None, poe=None):
        """Mean magnitude, distance and epsilon, weighted by the contributions."""
        p = self.pct(site, poe)
        if p.sum() == 0:
            return {"mag": np.nan, "dist": np.nan, "eps": np.nan}
        c = [(e[1:] + e[:-1]) / 2 for e in (self.mag, self.dist, self.eps)]
        return {k: float((p.sum(axis=tuple(a for a in range(4) if a != n)) * x).sum() / 100)
                for k, n, x in zip(("mag", "dist", "eps"), (1, 2, 3), c)}

    def label(self, i):
        s = self.sites
        if s.names is not None:
            return str(s.names[i])
        return f"{s.lon[i]:.2f}, {s.lat[i]:.2f}"


def poe_index(poes, poe):
    poes = np.asarray(poes, float)
    if isinstance(poe, (int, np.integer)):
        if not -len(poes) <= poe < len(poes):
            raise ValueError(f"PoE index {poe} out of range, {len(poes)} PoEs")
        return int(poe)
    k = np.flatnonzero(np.isclose(poes, float(poe), rtol=1e-4, atol=0))
    if not k.size:
        raise ValueError(f"no PoE {poe:g}, have {[float(p) for p in poes]}")
    return int(k[0])


def read_disagg(path, site=None, poe=None, imt=None, kind="Mag_Dist_Eps"):
    """Read the mean disaggregation from an OpenQuake datastore or CSV exports.

    Parameters
    ----------
    path : str, Path or list
        A ``calc_*.hdf5`` datastore (needs h5py; reads ``disagg-bins`` and
        ``disagg-stats``), one CSV export (``Mag_Dist_Eps-mean-0_12.csv``), a
        list of them, or a folder holding the ``<kind>-*.csv`` files, one per
        site.
    site : int, str, (lon, lat) or list, optional
        Keep this site, or a list of them: index, name or nearest point.
        Default all.
    poe : float or list, optional
        Keep these PoEs. Default all.
    imt : str, optional
        Needed when the output has several IMTs.
    kind : str
        The output, such as ``"Mag_Dist_Eps"``, ``"TRT_Mag_Dist"`` or
        ``"TRT_Mag_Dist_Eps"``.

    Returns
    -------
    Disagg
        PoEs sorted from the most to the least frequent.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(paths[0].glob(f"{kind}-*.csv"), key=natural)
        if not paths:
            raise FileNotFoundError(f"no {kind}-*.csv in {path}")
        calcs = {m.group(1) for q in paths if (m := re.search(r"_(\d+)\.csv$", q.name))}
        if len(calcs) > 1:
            raise ValueError(f"{path} holds the exports of calculations {sorted(calcs, key=int)}: pass the files")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    if len(paths) == 1 and paths[0].suffix.lower() in (".hdf5", ".h5"):
        d = from_datastore(paths[0], imt, kind)
    else:
        d = from_csv(paths, imt, kind)
    k = np.argsort(-np.asarray(d.poes, float), kind="stable")
    d = subset(d, None, k)
    if poe is not None:
        d = subset(d, None, [poe_index(d.poes, p) for p in np.atleast_1d(poe)])
    if site is not None:
        d = subset(d, [d.index(s, 0)[0] for s in (site if isinstance(site, list) else [site])], None)
    return d


def subset(d, i=None, j=None):
    v = d.values
    s = d.sites
    if i is not None:
        v = v[i]
        s = Sites(s.lon[i], s.lat[i], names=None if s.names is None else s.names[i])
    iml = d.iml
    if j is not None:
        v = v[:, j]
        iml = None if iml is None else iml[:, j]
    if i is not None and iml is not None:
        iml = iml[i]
    return Disagg(v, d.mag, d.dist, d.eps, d.trt, s, np.asarray(d.poes)[j] if j is not None else d.poes, d.imt, iml,
                  d.investigation_time, d.truncation, d.kind, d.meta)


def natural(p):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)]


def pick_imt(imts, imt):
    if imt is None:
        if len(imts) > 1:
            raise ValueError(f"several IMTs, choose one of {imts}")
        return 0
    if imt not in imts:
        raise ValueError(f"no IMT {imt!r}, have {imts}")
    return imts.index(imt)


def from_datastore(path, imt, kind):
    h5py = need("h5py", "hdf5")
    with h5py.File(path, "r") as f:
        if "disagg-bins" not in f:
            raise ValueError(f"no disaggregation in {path.name}")
        op = json.loads(text(f["oqparam"][()])) if "oqparam" in f else {}
        imts = list(op.get("hazard_imtls") or op.get("imtls") or {})
        group = "disagg-stats" if "disagg-stats" in f else "disagg-rlzs"
        have = sorted(f[group]) if group in f else []
        if kind not in have:
            raise ValueError(f"no {kind} output in {path.name}, have {have}")
        ds = f[f"{group}/{kind}"]
        dims = [text(x) for x in ds.attrs["shape_descr"]]
        a = ds[()]
        if group == "disagg-rlzs" and a.shape[-1] > 1:
            raise ValueError(f"{path.name} has {a.shape[-1]} realizations and no mean (disagg-stats)")
        b = f["disagg-bins"]
        edges = {k: b[k][()] for k in ("Mag", "Dist", "Eps") if k in b}
        trt = tuple(text(x) for x in b["TRT"][()]) if "TRT" in b else ("all",)
        sc = f["sitecol"]
        names = None
        if "custom_site_id" in sc:
            names = np.array([text(x) for x in sc["custom_site_id"][()]])
        sites = Sites(sc["lon"][()], sc["lat"][()], names=names)
        iml = f["hmap3"][()] if "hmap3" in f else None
    if not imts:
        imts = [f"imt{k}" for k in range(a.shape[dims.index("imt")])]
    k = pick_imt(imts, imt)
    a = np.take(a, k, axis=dims.index("imt"))
    dims.remove("imt")
    a = np.take(a, 0, axis=-1)
    dims = dims[:-1]
    poes = np.asarray(op.get("poes_disagg") or op.get("poes") or np.arange(a.shape[dims.index("poe")]), float)
    order = ["site_id", "poe"] + [x for x in DIMS if x in dims]
    a = np.transpose(a, [dims.index(x) for x in order])
    full = [a.shape[0], a.shape[1]] + [a.shape[order.index(x)] if x in order else 1 for x in DIMS]
    a = a.reshape(full)
    if "TRT" not in dims:
        trt = ("all",)
    mag, dist, eps = (edges[x] if x in dims else np.array([edges[x][0], edges[x][-1]]) for x in ("Mag", "Dist", "Eps"))
    if iml is not None and iml.shape == (sites.lon.size, len(imts), len(poes)):
        iml = iml[:, k, :]
    else:
        iml = None
    return Disagg(a, mag, dist, eps, trt, sites, poes, imts[k], iml, op.get("investigation_time"),
                  op.get("truncation_level"), kind)


def header(line):
    def floats(name):
        m = re.search(rf"{name}=\[([^\]]*)\]", line)
        return np.array([float(x) for x in m.group(1).split(",")]) if m else None

    h = {k: floats(f"{k}_bin_edges") for k in ("mag", "dist", "eps")}
    m = re.search(r"tectonic_region_types=\[([^\]]*)\]", line)
    h["trt"] = tuple(x.strip().strip("'\"") for x in m.group(1).split(",")) if m else None
    for k in ("lon", "lat", "investigation_time"):
        m = re.search(rf"(?<![a-z_]){k}=(-?[\d.eE+-]+)", line)
        h[k] = float(m.group(1)) if m else None
    return h


def from_csv(paths, imt, kind):
    dims = kind.split("_")
    rows, heads = [], []
    for p in paths:
        with open(p) as f:
            first = f.readline()
        if not first.startswith("#"):
            raise ValueError(f"{p.name} has no OpenQuake header line")
        h = header(first)
        if h["lon"] is None or h["mag"] is None:
            raise ValueError(f"{p.name}: no site or bin edges in the header")
        d = pd.read_csv(p, skiprows=1)
        need_cols = {"imt", "iml", "poe"} | {x.lower() for x in dims}
        if need_cols - set(d.columns):
            raise ValueError(f"{p.name} is not a {kind} export: columns {list(d.columns)}")
        val = [c for c in d.columns if c not in need_cols]
        if not val:
            raise ValueError(f"{p.name} has no contribution column")
        d = d.rename(columns={"mean" if "mean" in val else val[0]: "w"})
        rows.append(d)
        heads.append(h)
    h = heads[0]
    imts = list(dict.fromkeys(x for d in rows for x in d["imt"].astype(str)))
    im = imts[pick_imt(imts, imt)]
    poes = np.array(sorted({float(x) for d in rows for x in d["poe"]}, reverse=True))
    trt = h["trt"] if "TRT" in dims else ("all",)
    if "TRT" in dims and trt is None:
        trt = tuple(dict.fromkeys(x for d in rows for x in d["trt"].astype(str).str.strip()))
    mag, dist, eps = (h[x.lower()] if x in dims else np.array([h[x.lower()][0], h[x.lower()][-1]])
                      for x in ("Mag", "Dist", "Eps"))
    a = np.zeros((len(rows), poes.size, len(trt), mag.size - 1, dist.size - 1, eps.size - 1))
    iml = np.full((len(rows), poes.size), np.nan)
    for i, d in enumerate(rows):
        d = d[d["imt"].astype(str) == im]
        j = np.array([poe_index(poes, float(x)) for x in d["poe"]])
        t = np.zeros(len(d), int)
        if "TRT" in dims:
            t = np.array([trt.index(x) for x in d["trt"].astype(str).str.strip()])
        ix = [np.zeros(len(d), int) if x not in dims else
              np.clip(np.searchsorted(e, d[x.lower()].to_numpy(float)) - 1, 0, e.size - 2)
              for x, e in (("Mag", mag), ("Dist", dist), ("Eps", eps))]
        np.add.at(a[i], (j, t, *ix), d["w"].to_numpy(float))
        for jj in np.unique(j):
            iml[i, jj] = float(d["iml"].to_numpy(float)[j == jj][0])
    sites = Sites([x["lon"] for x in heads], [x["lat"] for x in heads])
    return Disagg(a, mag, dist, eps, trt, sites, poes, im, iml, h["investigation_time"], None, kind)
