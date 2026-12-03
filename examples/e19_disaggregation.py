"""
E19. Disaggregation
===================

Mean disaggregation of PGA at four cities, from an OpenQuake datastore reduced
to its disaggregation outputs: magnitude-distance bars stacked by epsilon and
the same contributions as cells with their margins at one city, the epsilon
distribution there by tectonic region for both return periods, and the share of
each region at every city.
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt

from pituplots import theme
from pituplots.io import read_disagg
from pituplots.stats import plot_disagg_eps, plot_disagg_mr, plot_disagg_trt

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

p = data / "disagg.hdf5"
d = read_disagg(p)
te = read_disagg(p, kind="TRT_Mag_Dist_Eps")
t = read_disagg(p, kind="TRT_Mag_Dist")
print(f"{d.sites.lon.size} sites, return periods {d.return_periods.round()} yr, regions {t.trt}")

with theme("report"):
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)
    plot_disagg_mr(d, ax=fig.add_subplot(gs[0, 0], projection="3d"), site="Santiago", poe=0.002105)
    plot_disagg_mr(d, ax=fig.add_subplot(gs[0, 1]), site="Santiago", poe=0.002105, kind="heatmap",
                   colorbar=False)
    plot_disagg_eps(te, ax=fig.add_subplot(gs[1, 0]), site="Santiago")
    plot_disagg_trt(t, ax=fig.add_subplot(gs[1, 1]))
    for s in ("png", "pdf"):
        fig.savefig(out / f"e19_disaggregation.{s}", dpi=200, bbox_inches="tight")

    axs = plot_disagg_mr(d, site="Concepción", poe=0.000404, kind="heatmap", by_eps=True)
    for s in ("png", "pdf"):
        axs.flat[0].figure.savefig(out / f"e19_disaggregation_eps.{s}", dpi=200)
