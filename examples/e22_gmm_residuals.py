"""
E22. Ground-motion residuals
============================

Interface records of PGA against three ground-motion models: the coverage of the
records in magnitude and distance, filled where Vs30 is measured; the
within-event residuals of one model against distance with their binned mean and
standard error; the event terms of the three models against magnitude; and the
normalised residuals against N(0, 1).
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pituplots import theme
from pituplots.stats import plot_coverage, plot_residual_hist, plot_residuals

data = Path(os.environ.get("PITUPLOTS_DATA", Path(__file__).parent / "data"))
out = Path(os.environ.get("PITUPLOTS_OUT", Path(__file__).parent / "output"))
out.mkdir(parents=True, exist_ok=True)

rec = pd.read_csv(data / "gm_records.csv").rename(columns={"event": "event_id"})
res = pd.read_csv(data / "gm_residuals.csv.gz").merge(rec, left_on="record", right_on="record")
ev = res.groupby(["model", "event_id"], as_index=False).agg(mw=("mw", "first"), db=("db", "first"))
COLORS = {"Model A": "#2166ac", "Model B": "#e0641e", "Model C": "#2e8b57"}

with theme("report"):
    fig, axs = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    plot_coverage(rec, ax=axs[0, 0], measured="vs30measured")
    plot_residuals(res[res.model == "Model A"], ax=axs[0, 1], x="rrup", y="dw", bins=10, ylim=(-3, 3),
                   title="Model A: within-event residuals")
    plot_residuals(ev, ax=axs[1, 0], x="mw", y="db", bins=[5, 5.5, 6, 6.5, 7, 7.5, 8, 9], by="model",
                   colors=COLORS, ylim=(-1.5, 1.5), title="Event terms")
    plot_residual_hist(res, ax=axs[1, 1], by="model", colors=COLORS)
    axs[1, 1].set_title("Normalised residuals")
    for s in ("png", "pdf"):
        fig.savefig(out / f"e22_gmm_residuals.{s}", dpi=200)
