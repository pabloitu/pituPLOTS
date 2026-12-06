"""
E24. Scatter styles
===================

Six ways to draw the same events, on the darkgrid theme: ``halo`` (filled, white
edge) with a magnitude key whose marker area grows 3.5 times per unit, ``ring``
(open circles by family), ``continuous`` (coloured by depth), ``highlight``
(one family forward, the rest grey), the density of depth against latitude as
hexagons over the points, and magnitude against depth with the distribution of
each along its axis.
"""
import os
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt

from pituplots import add_magnitude_key, magnitude_sizer, plot_catalog, theme
from pituplots.io import read_catalog
from pituplots.maps import dress_map
from pituplots.stats import plot_density, plot_joint

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

cat = read_catalog(data / "mechanisms.csv.gz", sep=",")
fam = cat.extra["family"].astype(str)
EXT = [-76, -64, -42, -17]
COLORS = {"in-slab": "#CD393B", "crustal": "#0B6E99"}
sizer = magnitude_sizer(4.5, size=2, growth=3.5)

with theme("darkgrid", size=9, background="white"):
    fig = plt.figure(figsize=(14, 12), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
    maps = [fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree()) for i in range(4)]
    for m in maps:
        dress_map(m, extent=EXT, gridlines=False)
    plot_catalog(cat, ax=maps[0], marker_style="halo", sizer=sizer, color="#0B6E99", legend=False)
    add_magnitude_key(maps[0], (5, 6, 7, 8), sizer=sizer, loc="lower left")
    maps[0].set_title("halo")
    plot_catalog(cat, ax=maps[1], marker_style="ring", sizer=sizer, color_by="family", colors=COLORS, legend=False)
    maps[1].set_title("ring")
    plot_catalog(cat, ax=maps[2], marker_style="continuous", sizer=sizer, color_by="depth", cmap="pitu.hcl_warm",
                 legend=False, clabel="Depth (km)")
    maps[2].set_title("continuous")
    plot_catalog(cat, ax=maps[3], color_by="family", highlight="crustal", sizer=sizer, colors=COLORS, legend=False)
    maps[3].set_title("highlight")
    d = fig.add_subplot(gs[1, :2])
    plot_density(cat.lat, cat.depth, ax=d, gridsize=35, log=True)
    d.set(xlabel="Latitude", ylabel="Depth (km)", title="density")
    d.invert_yaxis()
    j = fig.add_subplot(gs[1, 2:])
    plot_joint(cat.depth, cat.mag, by=fam, ax=j, colors=COLORS, size=6)
    j.set(xlabel="Depth (km)", ylabel="Mw")
    j.child_axes[0].set_title("joint")
    for s in ("png", "pdf"):
        fig.savefig(out / f"e24_scatters.{s}", dpi=200)
