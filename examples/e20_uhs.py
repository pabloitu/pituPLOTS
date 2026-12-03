"""
E20. Uniform hazard spectra
===========================

Mean spectra at three sites for 10% and 2% in 50 years, from an OpenQuake
datastore reduced to its mean hazard curves, on linear and on log periods.
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt

from pituplots import theme
from pituplots.io import read_datastore
from pituplots.stats import plot_uhs

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

oq = read_datastore(data / "uhs.hdf5")
print(oq)
with theme("report"):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    plot_uhs(oq, ax=axs[0], poes=(0.1, 0.02), window=50)
    plot_uhs(oq, ax=axs[1], poes=[0.1], window=50, xscale="log", sites=["Site A", "Site C"])
    for s in ("png", "pdf"):
        fig.savefig(out / f"e20_uhs.{s}", dpi=200)
