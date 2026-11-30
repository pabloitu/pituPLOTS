"""
E17. Hazard curves
==================

Three versions of a hazard model (432 realizations each) at two cities:
weighted mean and 2.5-97.5% envelope, PoE in 50 years, on a gray grid. The
OpenQuake datastores are reduced to their hazard curves.
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt

from pituplots import theme
from pituplots.io import read_datastore
from pituplots.stats import plot_curves

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

MODELS = {"model A": "a", "model B": "b", "model C": "c"}
CITIES = {"Iquique": (-70.14, -20.21), "Antofagasta": (-70.40, -23.65)}
models = {k: read_datastore(data / f"hazard_curves_{c}.hdf5") for k, c in MODELS.items()}
with theme("report"):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for a, (city, xy) in zip(axs, CITIES.items()):
        for name, oq in models.items():
            plot_curves(oq, ax=a, site=xy, window=50, label=name, xlim=(1e-2, 3))
        a.set_title(city)
    for s in ("png", "pdf"):
        fig.savefig(out / f"e17_hazard_curves.{s}", dpi=200)
