"""
E23. Themes
===========

The packaged looks side by side, each on a white background with the same four
panels: a rate field with its events, hazard curves of three models, a
frequency-magnitude distribution with its bootstrap band, and the share of each
tectonic region in the hazard at four cities. One sheet with the default font of
each theme, and one each in Latin Modern Roman (papers) and Latin Modern Sans
(slides). Pick one with ``theme(name, size=..., font=..., background=...)``.
"""
import os
from io import BytesIO
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np

from pituplots import Catalog, add_panel_label, plot_catalog, plot_grid, theme
from pituplots.io import read_catalog, read_datastore, read_disagg, read_rate_csv
from pituplots.maps import dress_map
from pituplots.stats import plot_curves, plot_disagg_trt, plot_fmd

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

THEMES = ["house", "journal", "report", "talk", "atlas", "mono", "darkgrid", "slate", "graphpaper", "hairline",
          "panel"]

g = read_rate_csv(data / "rate_pattern.csv", dh=0.01)
ev = read_catalog(data / "events.csv")
ext = [g.x_edges[0], g.x_edges[-1], g.y_edges[0], g.y_edges[-1]]
models = {k: read_datastore(data / f"hazard_curves_{c}.hdf5") for k, c in (("A", "a"), ("B", "b"), ("C", "c"))}
cat = read_catalog(data / "catalog.csv.gz", sep=",")
k = (cat.extra["class"].astype(str) == "slab_interface") & (cat.time >= np.datetime64("1980-01-01"))
inter = Catalog(cat.lon[k], cat.lat[k], cat.depth[k], cat.mag[k], cat.time[k])
trt = read_disagg(data / "disagg.hdf5", kind="TRT_Mag_Dist", poe=0.002105)


def sheet(name, font=None):
    with theme(name, size=9, font=font, background="white"):
        fig = plt.figure(figsize=(9, 6.4), layout="constrained")
        gs = fig.add_gridspec(2, 2)
        m = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
        dress_map(m, extent=ext, coastline=False, gridlines=False)
        plot_grid(g, ax=m, log=True, colorbar=False)
        plot_catalog(ev, ax=m, legend=False, size=4, max_size=60)
        a = fig.add_subplot(gs[0, 1])
        for label, oq in models.items():
            plot_curves(oq, ax=a, site=(-70.14, -20.21), window=50, label=f"model {label}", xlim=(1e-2, 3))
        b = fig.add_subplot(gs[1, 0])
        plot_fmd(inter, ax=b, mc=5.0, band=200)
        c = fig.add_subplot(gs[1, 1])
        plot_disagg_trt(trt, ax=c, annotate=False)
        for i, ax in enumerate((m, a, b, c)):
            add_panel_label(ax, i, loc="upper left" if i else "lower left")
        fig.suptitle(name + (f", {font}" if font else ""))
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        if font is None:
            fig.savefig(out / f"e23_theme_{name}.pdf")
        plt.close(fig)
    buf.seek(0)
    return plt.imread(buf)


for font in (None, "lm_roman", "lm_sans"):
    imgs = [sheet(n, font) for n in THEMES]
    cols = 3
    rows = -(-len(imgs) // cols)
    h, w = imgs[0].shape[:2]
    fig = plt.figure(figsize=(cols * w / 110, rows * h / 110), dpi=110, facecolor="white")
    for i, im in enumerate(imgs):
        ax = fig.add_axes([(i % cols) / cols, 1 - (i // cols + 1) / rows, 1 / cols, 1 / rows])
        ax.imshow(im)
        ax.axis("off")
    tag = "" if font is None else f"_{font}"
    for s in ("png", "pdf"):
        fig.savefig(out / f"e23_themes{tag}.{s}", dpi=110, facecolor="white")
    plt.close(fig)
