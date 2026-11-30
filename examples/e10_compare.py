"""
E10. Model comparison
=====================

Two branches of a forecast, low and high b-value, on a shared scale and their
percent difference on a symmetric one.
"""
import os
from pathlib import Path

from pituplots import compare_grids, theme
from pituplots.io import read_csep_grid

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

a = read_csep_grid(data / "forecast_low_b.hdf5")
b = read_csep_grid(data / "forecast_high_b.hdf5")
with theme("report"):
    fig, axs = compare_grids(a, b, log=True, kind="pct", titles=("low b", "high b", "low vs high"), figsize=(15, 5),
                             clabel=r"$\log_{10}$ rate", dlabel="% difference")
    for s in ("png", "pdf"):
        fig.savefig(out / f"e10_compare.{s}", dpi=200, bbox_inches="tight")
