"""
E21. Focal mechanisms
=====================

Beach balls of the larger events on a map, coloured by family and sized by
magnitude; the same events on a section, seen across it; every mechanism on the
Kaverina diagram with the FMC classes; and a table of representative nodal
planes per group, each ball labelled with its weight. Mechanisms are read from
strike, dip and rake; events without them fall back to their moment tensor.
"""
import os
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pituplots import Catalog, add_profile_map, make_profile, plot_mechanisms, plot_section, theme
from pituplots.io import read_catalog
from pituplots.maps import dress_map
from pituplots.stats import plot_kaverina
from pituplots.stats.mech import fmc_class, plunges_of

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

FAMILY = {"in-slab": "#a50f15", "crustal": "#e0641e"}
KIND = {"normal": "#2166ac", "reverse": "#a50f15", "strike-slip": "#2e8b57"}

cat = read_catalog(data / "mechanisms.csv.gz", sep=",")
fam = cat.extra["family"].astype(str)
print(pd.Series(fmc_class(plunges_of(cat))).value_counts().to_string())
big = cat.mag >= 6.3
sub = Catalog(cat.lon[big], cat.lat[big], cat.depth[big], cat.mag[big], extra={k: v[big] for k, v in cat.extra.items()})
p = make_profile((-71.5, -31), azimuth=90, length=(-100, 450), width=150)
npd = pd.read_csv(data / "nodal_planes.csv")

with theme("report"):
    fig = plt.figure(figsize=(15, 12), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])
    m = fig.add_subplot(gs[:, 0], projection=ccrs.PlateCarree())
    dress_map(m, extent=[-77, -64, -45, -17])
    plot_mechanisms(sub, ax=m, size_by="mag", size=7, max_size=22, color_by="family", colors=FAMILY)
    add_profile_map(m, p, labels=["A"], color="0.2")
    m.set_title(f"M ≥ 6.3, {big.sum()} events")

    a = fig.add_subplot(gs[0, 1])
    plot_section(cat, p, ax=a, ve=1, zmax=250, color="0.6", size=2, max_size=60, power=3, legend=False,
                 title="Section A, 150 km wide")
    plot_mechanisms(sub, ax=a, profile=p, size_by="mag", size=8, max_size=22, color_by="family", colors=FAMILY)

    g = gs[1, 1].subgridspec(1, 2, width_ratios=[1, 1.1])
    k = fig.add_subplot(g[0])
    plot_kaverina(cat, ax=k, size_by="mag", size=2, max_size=60, color_by="family", colors=FAMILY,
                  labels="classes")
    k.set_title("All mechanisms")

    t = fig.add_subplot(g[1])
    groups = list(dict.fromkeys(npd.group))
    row = npd.groupby("group").cumcount().to_numpy()
    y = np.array([groups.index(x) for x in npd.group])
    plot_mechanisms(npd, ax=t, xy=(row, y), size=14 + 20 * npd.weight.to_numpy(), color_by="kind", colors=KIND)
    for x0, y0, w in zip(row, y, npd.weight):
        t.text(x0 + 0.28, y0, f"{w:.2f}", va="center", fontsize="small")
    t.set(xlim=(-0.6, 1.9), ylim=(len(groups) - 0.5, -0.5), xticks=[], yticks=range(len(groups)))
    t.set_yticklabels(groups)
    t.set_title("Nodal planes by group, with weights")
    for s in t.spines.values():
        s.set_visible(False)
    for s in ("png", "pdf"):
        fig.savefig(out / f"e21_mechanisms.{s}", dpi=200)
