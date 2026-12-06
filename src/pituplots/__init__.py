from importlib.metadata import PackageNotFoundError, version

from pituplots.basemaps import add_basemap, get_basemap, register_basemap
from pituplots.catalogs import add_magnitude_key, highlight, magnitude_sizer, plot_catalog, size_by_value
from pituplots.composite import compare_grids, panels, strip_panels
from pituplots.elements import (add_class_legend, add_colorbar, add_labels, add_locator, add_panel_label,
                                add_scalebar, add_size_legend)
from pituplots.errors import ConsistencyError, MissingDependency, PituplotsWarning
from pituplots.grids import plot_field, plot_grid, plot_sites
from pituplots.io.containers import Catalog, Grid, Profile, Sites, unwrap_lon
from pituplots.maps import add_gridlines, extent_from, make_map
from pituplots.sections import add_profile_map, add_slab, make_profile, plot_section, profiles_from_line, project
from pituplots.style.cmaps import alpha_cmap, class_breaks, discrete_cmap, muted
from pituplots.style.palettes import centre_alpha, colormaps, depth_classes, depth_color, palette, palettes
from pituplots.style.axes import darkgrid
from pituplots.style.themes import theme, use_theme
from pituplots.mechanisms import plot_mechanisms
from pituplots.vectors import plot_lines, plot_points, plot_polygons, plot_region, plot_sources

try:
    __version__ = version("pituPLOTS")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "add_magnitude_key",
    "Catalog",
    "ConsistencyError",
    "Grid",
    "MissingDependency",
    "PituplotsWarning",
    "Profile",
    "Sites",
    "add_basemap",
    "add_class_legend",
    "add_colorbar",
    "add_gridlines",
    "add_labels",
    "add_locator",
    "add_panel_label",
    "add_profile_map",
    "add_scalebar",
    "add_size_legend",
    "add_slab",
    "alpha_cmap",
    "centre_alpha",
    "class_breaks",
    "colormaps",
    "compare_grids",
    "darkgrid",
    "depth_classes",
    "depth_color",
    "discrete_cmap",
    "extent_from",
    "get_basemap",
    "highlight",
    "make_map",
    "magnitude_sizer",
    "make_profile",
    "muted",
    "palette",
    "palettes",
    "panels",
    "plot_catalog",
    "plot_field",
    "plot_grid",
    "plot_lines",
    "plot_mechanisms",
    "plot_points",
    "plot_polygons",
    "plot_region",
    "plot_section",
    "plot_sites",
    "plot_sources",
    "profiles_from_line",
    "project",
    "register_basemap",
    "size_by_value",
    "strip_panels",
    "theme",
    "unwrap_lon",
    "use_theme",
]
