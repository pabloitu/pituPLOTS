import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from pituplots import (Catalog, Grid, centre_alpha, colormaps, depth_classes, palette, palettes, plot_catalog,
                       plot_grid)
from pituplots.style.palettes import DATA, DEPTH_EDGES, GROUPS, OTHER, source


def lightness(cmap, n=64):
    c = matplotlib.colormaps[cmap](np.linspace(0, 1, n))[:, :3]
    return c @ [0.299, 0.587, 0.114]


def test_every_colormap_is_registered_both_ways():
    for name in colormaps():
        assert name in matplotlib.colormaps and f"{name}_r" in matplotlib.colormaps
    assert set(colormaps()) == {f"pitu.{k}" for g in GROUPS for k in DATA[g]}


def test_groups():
    assert "pitu.hcl_warm" in colormaps("sequential")
    assert "pitu.pt_coral" in colormaps("points")
    assert "pitu.balance" in colormaps("diverging")
    assert "pitu.batlow" in colormaps("rainbow")
    with pytest.raises(ValueError):
        colormaps("qualitative")


@pytest.mark.parametrize("name", [n for n in colormaps("sequential") + colormaps("points") if n != "pitu.hawaii"])
def test_sequential_light_to_dark(name):
    j = lightness(name)
    assert j[0] > j[-1]
    assert np.all(np.diff(j) < 0.02), "lightness must not rise along a sequential map"


@pytest.mark.parametrize("name", colormaps("diverging"))
def test_diverging_light_centre(name):
    j = lightness(name, 65)
    assert j[32] > j[0] and j[32] > j[-1]


def test_no_data_is_transparent():
    for name in colormaps():
        assert matplotlib.colormaps[name].get_bad()[-1] == 0


def test_palette():
    assert len(palette("petroff10")) == 7
    assert palette("tol_muted", 3, other=True)[-1] == OTHER
    assert all(len(to_rgb(c)) == 3 for p in palettes() for c in palette(p))
    with pytest.raises(ValueError, match="merge classes"):
        palette("dark2", 9)
    with pytest.raises(ValueError, match="unknown"):
        palette("jet")


def test_sources():
    assert "Crameri" in source("pitu.batlow_r")
    assert "Petroff" in source("petroff10")
    assert all(source(n) for n in colormaps() + palettes())


def test_centre_alpha():
    c = centre_alpha("pitu.balance")
    assert c(0.5)[-1] < 0.05 and c(0.0)[-1] == 1 and c(1.0)[-1] == 1
    assert centre_alpha("pitu.balance", floor=0.3)(0.5)[-1] == pytest.approx(0.3, abs=0.02)


def test_depth_classes():
    cm, norm = depth_classes()
    assert cm.N == len(DEPTH_EDGES) - 1 and norm(10) == 0 and norm(250) == cm.N - 2 and norm(650) == cm.N - 1


def test_depth_color():
    from pituplots import depth_color

    c = depth_color([5, 15, 30, 650, np.nan, 900, -1])
    assert c[0] == c[1] == c[6] and c[0] != c[2] and c[3] == c[5] and c[4] == OTHER.lower()
    assert len(set(depth_color(np.array(DEPTH_EDGES[:-1]) + 1))) == len(DEPTH_EDGES) - 1
    assert depth_color(25, edges=(0, 50, 100))[0] != depth_color(75, edges=(0, 50, 100))[0]
    assert depth_color(10).shape == (1,)


def test_plot_grid_centre_and_transparent_bad():
    z = np.array([[-1.0, np.nan], [0.0, 1.0]])
    ax = plot_grid(Grid(z, [0, 1, 2], [0, 1, 2]), cmap="pitu.sunset", alpha="centre", vmin=-1, vmax=1,
                   coastline=False, gridlines=False)
    cm = ax.collections[0].get_cmap()
    assert cm(0.5)[-1] < 0.05 and cm.get_bad()[-1] == 0
    ax = plot_grid(Grid(z, [0, 1, 2], [0, 1, 2]), cmap="pitu.sunset", alpha=0.7, coastline=False, gridlines=False)
    assert ax.collections[0].get_cmap().get_bad()[-1] == 0
    with pytest.raises(ValueError):
        plot_grid(Grid(z, [0, 1, 2], [0, 1, 2]), alpha="edges", coastline=False, gridlines=False)


def test_catalog_palette_and_markers():
    cat = Catalog([0, 1, 2], [0, 1, 2], mag=[3, 4, 5], extra={"cls": np.array(["a", "b", "a"])})  # a most frequent
    ax = plot_catalog(cat, color_by="cls", colors="tol_muted", markers=True, legend=False,
                      coastline=False, gridlines=False)
    h = {t.get_text(): l for t, l in zip(ax.get_legend().get_texts(), ax.get_legend().legend_handles)}
    assert np.allclose(h["a"].get_facecolor()[0][:3], to_rgb(palette("tol_muted")[0]))
    assert np.allclose(h["b"].get_facecolor()[0][:3], to_rgb(palette("tol_muted")[1]))
    paths = {k: v.get_paths()[0].vertices.shape for k, v in h.items()}
    assert paths["a"] != paths["b"]


def test_catalog_palette_other_is_grey():
    cat = Catalog([0, 1, 2, 3], [0, 1, 2, 3], mag=[3, 4, 5, 6], extra={"cls": np.array(["a", "Other", "b", "b"])})
    ax = plot_catalog(cat, color_by="cls", colors="petroff10", legend=False, coastline=False, gridlines=False)
    h = {t.get_text(): l for t, l in zip(ax.get_legend().get_texts(), ax.get_legend().legend_handles)}
    assert np.allclose(h["Other"].get_facecolor()[0][:3], to_rgb(OTHER))
    assert np.allclose(h["b"].get_facecolor()[0][:3], to_rgb(palette("petroff10")[0]))
