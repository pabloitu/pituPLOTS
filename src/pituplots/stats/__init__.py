from pituplots.stats.catalogs import (b_value, gr_model, mc_maxc, plot_b_stability, plot_cumulative, plot_fmd,
                                     plot_magnitude_time, plot_mfd, weichert)
from pituplots.stats.disagg import plot_disagg_eps, plot_disagg_mr, plot_disagg_trt
from pituplots.stats.hazard import plot_curves, plot_uhs
from pituplots.stats.kaverina import plot_kaverina
from pituplots.stats.residuals import binned, plot_coverage, plot_residual_hist, plot_residuals
from pituplots.stats.scatter import plot_density, plot_joint

__all__ = ["b_value", "binned", "gr_model", "mc_maxc", "plot_b_stability", "plot_coverage", "plot_cumulative",
           "plot_curves", "plot_density", "plot_disagg_eps", "plot_disagg_mr", "plot_disagg_trt", "plot_fmd",
           "plot_joint", "plot_kaverina", "plot_magnitude_time", "plot_mfd", "plot_residual_hist", "plot_residuals",
           "plot_uhs", "weichert"]
