import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pituplots.io import Disagg, read_disagg
from pituplots.stats import plot_disagg_eps, plot_disagg_mr, plot_disagg_trt

try:
    import h5py
except ImportError:
    h5py = None
pytestmark = pytest.mark.skipif(h5py is None, reason="needs the [hdf5] extra")

KINDS = ("Mag_Dist_Eps", "TRT_Mag_Dist", "TRT_Mag_Dist_Eps")


def write_ds(path, v, eps=(-3, 0, 3), trt=None, poes=(0.1, 0.01)):
    """Mag_Dist_Eps (or TRT_Mag_Dist_Eps) of v, (sites, [trt], mag, dist, eps, poes)."""
    dims = ["site_id"] + (["TRT"] if trt else []) + ["Mag", "Dist", "Eps", "imt", "poe", "Z"]
    a = np.asarray(v, float)[..., None, :, None]
    n = a.shape[0]
    mag, dist = np.arange(a.shape[-6] + 1) * 0.5 + 5, np.arange(a.shape[-5] + 1) * 20.0
    with h5py.File(path, "w") as f:
        f["oqparam"] = json.dumps({"hazard_imtls": {"PGA": [0.1, 0.2]}, "investigation_time": 50.0,
                                   "poes_disagg": list(poes), "truncation_level": 3})
        f["sitecol/lon"], f["sitecol/lat"], f["sitecol/sids"] = np.arange(n) * 1.0, np.zeros(n), np.arange(n)
        f["disagg-bins/Mag"], f["disagg-bins/Dist"], f["disagg-bins/Eps"] = mag, dist, np.asarray(eps, float)
        if trt:
            f["disagg-bins/TRT"] = np.array([t.encode() for t in trt])
        k = ("TRT_" if trt else "") + "Mag_Dist_Eps"
        f[f"disagg-stats/{k}"] = a
        f[f"disagg-stats/{k}"].attrs["shape_descr"] = dims
    return path


def toy(tmp_path, zero=False, eps=(-3, 0, 3)):
    v = np.random.default_rng(1).random((2, 3, 2, len(eps) - 1, 2))
    if zero:
        v[1] = 0
    return read_disagg(write_ds(tmp_path / "toy.hdf5", v, eps))


def test_datastore_shapes(data):
    d = read_disagg(data / "disagg/datastore.hdf5")
    assert isinstance(d, Disagg)
    assert d.values.shape == (2, 2, 1, 19, 20, 8)
    assert d.trt == ("all",) and not d.has_trt and d.imt == "PGA"
    assert d.poes[0] > d.poes[1]
    assert d.return_periods == pytest.approx([475, 2475], abs=1)
    assert d.truncation == 3 and d.iml.shape == (2, 2) and np.all(d.iml > 0)
    assert (d.mag.size, d.dist.size, d.eps.size) == (20, 21, 9)
    t = read_disagg(data / "disagg/datastore.hdf5", kind="TRT_Mag_Dist")
    assert t.values.shape == (2, 2, 3, 19, 20, 1) and t.has_trt and len(t.trt) == 3
    assert t.eps.size == 2


@pytest.mark.parametrize("kind", ["Mag_Dist_Eps", "TRT_Mag_Dist"])
def test_csv_matches_datastore(data, kind):
    a = read_disagg(data / "disagg/datastore.hdf5", kind=kind)
    b = read_disagg(data / "disagg", kind=kind)
    c = read_disagg(sorted((data / "disagg").glob(f"{kind}-*.csv")), kind=kind)
    for x in (b, c):
        np.testing.assert_allclose(x.values, a.values, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(x.iml, a.iml, rtol=1e-5)
        np.testing.assert_allclose(x.sites.lon, a.sites.lon, atol=1e-4)
        assert x.trt == a.trt and np.allclose(x.poes, a.poes) and x.investigation_time == a.investigation_time
    one = read_disagg(sorted((data / "disagg").glob(f"{kind}-*.csv"))[1], kind=kind)
    np.testing.assert_allclose(one.values[0], a.values[1], rtol=1e-5, atol=1e-12)


def test_selection(data):
    p = data / "disagg/datastore.hdf5"
    d = read_disagg(p, site=1, poe=0.000404)
    assert d.values.shape[:2] == (1, 1) and d.poes[0] == pytest.approx(0.000404)
    full = read_disagg(p)
    near = read_disagg(p, site=(full.sites.lon[1] + 0.01, full.sites.lat[1]))
    assert near.sites.lon[0] == full.sites.lon[1]
    assert read_disagg(p, site=[1, 0]).sites.lon.tolist() == full.sites.lon[::-1].tolist()
    np.testing.assert_allclose(full.pct(1, 0).sum(), 100)
    m = full.means(0, 0)
    assert 4.75 < m["mag"] < 9.5 and 0 < m["dist"] < 400 and -3 < m["eps"] < 3


def test_errors(data, tmp_path):
    p = data / "disagg/datastore.hdf5"
    with pytest.raises(ValueError, match="no PoE"):
        read_disagg(p, poe=0.5)
    with pytest.raises(ValueError, match="out of range"):
        read_disagg(p, site=7)
    with pytest.raises(ValueError, match="no site named"):
        read_disagg(p, site="nowhere")
    with pytest.raises(ValueError, match="no Mag output"):
        read_disagg(p, kind="Mag")
    with pytest.raises(ValueError, match="kind must be"):
        read_disagg(p, kind="Lon_Lat")
    with pytest.raises(ValueError, match="no IMT"):
        read_disagg(p, imt="SA(1.0)")
    with pytest.raises(FileNotFoundError):
        read_disagg(tmp_path / "missing.hdf5")
    with pytest.raises(FileNotFoundError):
        read_disagg(tmp_path, kind="Mag_Dist_Eps")
    with h5py.File(tmp_path / "curves.hdf5", "w") as f:
        f["oqparam"] = "{}"
    with pytest.raises(ValueError, match="no disaggregation"):
        read_disagg(tmp_path / "curves.hdf5")
    with pytest.raises(ValueError, match="2 sites"):
        read_disagg(p).pct()
    with pytest.raises(ValueError, match="2 PoEs"):
        read_disagg(p).index(0)
    for k in ("1", "2"):
        (tmp_path / f"Mag_Dist_Eps-mean-0_{k}.csv").write_text("#,x\n")
    with pytest.raises(ValueError, match="calculations"):
        read_disagg(tmp_path)


def test_ax_supplied_or_new(data):
    d = read_disagg(data / "disagg/datastore.hdf5")
    t = read_disagg(data / "disagg/datastore.hdf5", kind="TRT_Mag_Dist_Eps")
    fig = plt.figure()
    a, b, c = fig.add_subplot(221), fig.add_subplot(222), fig.add_subplot(223)
    z = fig.add_subplot(224, projection="3d")
    assert plot_disagg_mr(d, ax=a, site=0, poe=0, kind="heatmap") is a
    assert plot_disagg_eps(t, ax=b, site=0) is b
    assert plot_disagg_trt(t, ax=c) is c
    assert plot_disagg_mr(d, ax=z, site=0, poe=0) is z
    assert len(a.child_axes) == 2 and len(c.patches) == 2 * 2 * 3
    for ax in (plot_disagg_mr(d, site=1, poe=1, kind="heatmap", margins=False), plot_disagg_eps(d, site=1, poe=0),
               plot_disagg_trt(t, poe=0.002105, labels=["a", "b"])):
        assert ax.figure is not fig
    axs = plot_disagg_mr(d, site=0, poe=0, kind="heatmap", by_eps=True)
    assert axs.size == 8


def test_plot_errors(data):
    d = read_disagg(data / "disagg/datastore.hdf5")
    t = read_disagg(data / "disagg/datastore.hdf5", kind="TRT_Mag_Dist")
    with pytest.raises(ValueError, match="3D axes"):
        plot_disagg_mr(d, ax=plt.figure().add_subplot(), site=0, poe=0)
    with pytest.raises(ValueError, match="own figure"):
        plot_disagg_mr(d, ax=plt.figure().add_subplot(), site=0, poe=0, kind="heatmap", by_eps=True)
    with pytest.raises(ValueError, match="kind must be"):
        plot_disagg_mr(d, site=0, poe=0, kind="pie")
    with pytest.raises(ValueError, match="2 sites"):
        plot_disagg_mr(d, poe=0)
    with pytest.raises(ValueError, match="no tectonic regions"):
        plot_disagg_trt(d)
    with pytest.raises(ValueError, match="no epsilon"):
        plot_disagg_eps(t, site=0)
    with pytest.raises(ValueError, match="labels"):
        plot_disagg_trt(t, labels=["a"])
    with pytest.raises(TypeError):
        plot_disagg_mr(d.values)


def test_all_zero_site(tmp_path):
    d = toy(tmp_path, zero=True)
    with pytest.raises(ValueError, match="no contribution"):
        plot_disagg_mr(d, site=1, poe=0, kind="heatmap")
    assert np.isnan(d.means(1, 0)["mag"]) and d.pct(1, 0).sum() == 0
    ax = plot_disagg_eps(d, site=1)
    assert not ax.patches
    plot_disagg_mr(d, site=0, poe=0)


def test_single_eps_bin(tmp_path):
    d = toy(tmp_path, eps=(-3, 3))
    assert d.values.shape[-1] == 1
    ax = plot_disagg_eps(d, site=0, poe=0)
    assert len(ax.patches) == 1 and ax.patches[0].get_height() == pytest.approx(100)
    ax = plot_disagg_mr(d, site=0, poe=0, kind="heatmap")
    assert ax.child_axes[0].get_legend() is None
    assert plot_disagg_mr(d, site=0, poe=0).get_legend() is None


def test_trt_from_toy(tmp_path):
    v = np.random.default_rng(2).random((1, 2, 3, 2, 2, 2))
    d = read_disagg(write_ds(tmp_path / "t.hdf5", v, trt=["crust", "slab"]), kind="TRT_Mag_Dist_Eps")
    ax = plot_disagg_trt(d, colors={"crust": "green"})
    assert ax.patches[0].get_facecolor()[:3] == pytest.approx((0, 0.5, 0), abs=0.01)
    ax = plot_disagg_eps(d, poe=0.1, truncation=0)
    assert not ax.lines
