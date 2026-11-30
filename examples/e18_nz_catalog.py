"""
E18. New Zealand catalog, sections and statistics
=================================================

The NZ catalog (32,296 events, Mw >= 3.5, 1460-2020) since 1990, coloured by
depth on a map with the testing region, two depth sections across the Hikurangi
slab on the same colour and size scales, and its FMD, magnitude against time,
cumulative counts and b-value stability. Settings are in ``e18_nz_catalog.yaml``,
or a YAML path given as the first argument.
"""
import os
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import yaml

from pituplots import (add_panel_label, add_profile_map, make_profile, plot_catalog, plot_region,
                       plot_section, theme)
from pituplots.io import read_catalog, read_csep_nodes
from pituplots.maps import dress_map
from pituplots.stats import mc_maxc, plot_b_stability, plot_cumulative, plot_fmd, plot_magnitude_time

here = Path(__file__).parent
cfg = yaml.safe_load(Path(sys.argv[1] if len(sys.argv) > 1 else here / "e18_nz_catalog.yaml").read_text())
data = Path(os.environ.get("PITUPLOTS_DATA", here / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", here / "output"))
out.mkdir(parents=True, exist_ok=True)

cat = read_catalog(data / cfg["catalog"])
region = read_csep_nodes(data / cfg["region"])
recent = cat[cat.time >= np.datetime64(cfg["start"])]
m, s, st = cfg["map"], cfg["sections"], cfg["stats"]
ps = [make_profile(p["p0"], azimuth=p["azimuth"], length=p["length"], width=s["width"]) for p in s["profiles"]]
names = [p["name"] for p in s["profiles"]]
depth = np.clip(recent.depth, 0, m["zmax"])

with theme(cfg["theme"]):
    # map and sections
    fig = plt.figure(figsize=m["figsize"], layout="constrained")
    gs = fig.add_gridspec(len(ps), 2, width_ratios=[1, 1])
    ax = fig.add_subplot(gs[:, 0], projection=ccrs.PlateCarree(central_longitude=180))
    dress_map(ax, extent=m["extent"])
    plot_region(region, ax=ax)
    plot_catalog(recent, ax=ax, color_by=depth, cmap=m["cmap"], vmin=0, vmax=m["zmax"], clabel="Depth (km)", mag_ticks=m["mag_ticks"],
                 legend_loc="upper left", **m["style"])
    add_profile_map(ax, ps, labels=names, color="#d62728", lw=1.2)
    ax.set_title(f"{len(recent):,} events since {cfg['start'][:4]}")
    for i, (p, name) in enumerate(zip(ps, names)):
        a = fig.add_subplot(gs[i, 1])
        plot_section(recent, p, ax=a, ve=s["ve"], zmax=s["zmax"], color_by=depth,
                     cmap=m["cmap"], vmin=0, vmax=m["zmax"], title=f"{name}, {p.width:.0f} km swath",
                     **m["style"])
        a.axvline(0, color="k", lw=0.8)
    for e in ("png", "pdf"):
        fig.savefig(out / f"e18_nz_map_sections.{e}", dpi=200)

    # statistics
    mc = mc_maxc(recent.mag)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    plot_fmd(recent, ax=axs[0, 0], mc=mc, label=f"since {cfg['start'][:4]}")
    plot_magnitude_time(cat, ax=axs[0, 1], color_by=np.clip(cat.depth, 0, m["zmax"]), cmap=m["cmap"],
                        clabel="Depth (km)", start=np.datetime64("1900-01-01"), end=np.datetime64("2021-01-01"),
                        edgecolor="none")
    plot_cumulative(recent, ax=axs[1, 0], mag_min=st["mag_min"], poisson=True)
    plot_b_stability(recent, ax=axs[1, 1], min_events=st["min_events"], adopted=mc)
    for a, t, loc in zip(axs.flat, "abcd", ["upper left"] * 2 + ["lower right", "upper left"]):
        add_panel_label(a, t, loc=loc)
    for e in ("png", "pdf"):
        fig.savefig(out / f"e18_nz_catalog_stats.{e}", dpi=150)
