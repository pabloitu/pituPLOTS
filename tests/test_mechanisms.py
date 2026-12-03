import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from pituplots import Catalog, make_map, make_profile, plot_mechanisms
from pituplots.mechanisms import beach_path
from pituplots.stats import mech as M
from pituplots.stats import plot_kaverina


def harvard(sdr):
    n, s = M.vectors(*np.atleast_2d(sdr).T)
    m = np.einsum("ni,nj->nij", n, s)
    m = m + np.swapaxes(m, 1, 2)
    return m[:, 2, 2], m[:, 0, 0], m[:, 1, 1], m[:, 0, 2], -m[:, 1, 2], -m[:, 0, 1]


def test_plunges_and_classes():
    pl = M.plunges([0, 0, 0, 90], [45, 45, 90, 90], [90, -90, 0, 180])
    np.testing.assert_allclose(pl, [[0, 90, 0], [90, 0, 0], [0, 0, 90], [0, 0, 90]], atol=1e-9)
    assert list(M.fmc_class(pl)) == ["R", "N", "SS", "SS"]
    assert list(M.fmc_class([[52, 18, 34], [52, 34, 18], [34, 18, 52], [18, 34, 52], [18, 52, 34]])) == \
        ["N-SS", "N", "SS-N", "SS-R", "R-SS"]


@pytest.mark.parametrize("sdr", [(30, 60, 45), (200, 20, 100), (0, 90, 0), (123, 75, -160), (10, 90, 90)])
def test_tensor_and_auxiliary_round_trip(sdr):
    out = np.c_[M.from_tensor(*harvard(sdr))][0]
    assert M.kagan(sdr, tuple(out)) < 0.01
    assert M.kagan(sdr, tuple(np.c_[M.auxiliary(*sdr)][0])) < 0.01


def test_kagan():
    assert M.kagan((0, 45, 90), (0, 45, -90)) == pytest.approx(90)
    assert M.kagan((0, 45, 90), (0, 45, 90)) == pytest.approx(0, abs=1e-4)
    a = M.kagan(np.array([[0, 45, 90], [0, 90, 0]]), np.array([[0, 45, -90], [0, 90, 0]]))
    assert a.shape == (2,) and a[1] == pytest.approx(0, abs=1e-4)
    assert 0 <= M.kagan((10, 30, 50), (200, 70, -10)) <= 120


def test_representative():
    s, d, r = M.representative([0, 2, -3], [45, 44, 46], [90, 88, 92])
    assert M.kagan((s, d, r), (0, 45, 90)) < 3
    s, d, r = M.representative([0, 0], [45, 45], [90, 90], weights=[1, 0.5])
    assert M.kagan((s, d, r), (0, 45, 90)) < 0.01


def test_mechanism_columns(data):
    e = pd.read_csv(data / "mechanisms/events.csv")
    m = M.mechanisms(e)
    assert m.shape == (len(e), 3) and np.isfinite(m[1]).all()
    assert np.isfinite(M.mechanisms(e.drop(columns=["strike1", "dip1", "rake1"]).dropna())).all()
    with pytest.raises(ValueError, match="no strike"):
        M.mechanisms(e[["lon", "lat"]])
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        M.mechanisms(np.ones((2, 2)))
    pl = M.plunges_of(pd.DataFrame({"pP": [10.0], "pT": [70.0], "pB": [15.0]}))
    assert pl.tolist() == [[10, 70, 15]]
    with pytest.raises(ValueError, match="missing"):
        M.from_tensor(np.nan, 1, 1, 0, 0, 0)


@pytest.mark.parametrize("sdr", [(0, 90, 0), (45, 90, 180), (0, 45, 90), (0, 89.999, 0)])
def test_beach_path(sdr):
    v = beach_path(*sdr).vertices
    assert len(v) and np.hypot(*v.T).max() <= 0.5 + 1e-9
    for view in ("map", "section"):
        p = beach_path(*sdr, view=view, azimuth=30)
        g = np.random.default_rng(0).uniform(-0.5, 0.5, (4000, 2))
        g = g[np.hypot(*g.T) < 0.5]
        assert p.contains_points(g).mean() == pytest.approx(0.5, abs=0.05)
    assert len(beach_path(np.nan, 1, 1).vertices) == 0


def test_plot_mechanisms_map_section_table(data):
    e = pd.read_csv(data / "mechanisms/events.csv")
    cat = Catalog(e.lon, e.lat, e.depth, e.mw, extra={k: e[k].to_numpy() for k in e.columns[4:]})
    ax = plot_mechanisms(cat, extent=[-77, -64, -45, -17], coastline=False, gridlines=False)
    pcs = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert len(pcs) == 3 and len(pcs[1].get_paths()) == len(e)
    a = make_map(extent=[-77, -64, -45, -17], coastline=False, gridlines=False)
    assert plot_mechanisms(e, ax=a, size_by="mag", color_by="family") is a
    s = [c for c in a.collections if isinstance(c, PathCollection)][0].get_sizes()
    assert s.min() < s.max()
    sec = plt.figure().add_subplot()
    p = make_profile((-71.5, -31), azimuth=90, length=(-100, 450), width=300)
    plot_mechanisms(cat, ax=sec, profile=p, color_by=e.depth.to_numpy())
    n = len([c for c in sec.collections if isinstance(c, PathCollection)][0].get_offsets())
    assert 0 < n < len(e)
    t = plot_mechanisms(np.array([[0, 45, 90], [0, 90, 0]]), xy=([0, 1], [0, 0]), size=[10, 20])
    assert len(t.collections) == 3 and t.get_xlim()[0] < 0


def test_plot_mechanisms_errors(data):
    e = pd.read_csv(data / "mechanisms/events.csv")
    with pytest.raises(ValueError, match="section needs ax"):
        plot_mechanisms(e, profile=make_profile((-71.5, -31), azimuth=90, length=(0, 100)))
    with pytest.raises(ValueError, match="positions"):
        plot_mechanisms(e, xy=([0], [0]))
    with pytest.raises(ValueError, match="lon/lat"):
        plot_mechanisms(np.ones((2, 3)))
    with pytest.raises(ValueError, match="unknown keywords"):
        plot_mechanisms(np.ones((1, 3)), xy=([0], [0]), wobble=1)
    with pytest.raises(ValueError, match="size_by"):
        plot_mechanisms(e, size_by=[1, 2], coastline=False)


def test_plot_kaverina(data):
    e = pd.read_csv(data / "mechanisms/events.csv")
    ax = plot_kaverina(e)
    assert ax.collections[0].get_offsets().shape[0] == len(e) and not ax.axison
    a = plt.figure().add_subplot()
    assert plot_kaverina(e, ax=a, kind="frohlich", labels="classes", color_by="family", size_by="mag") is a
    assert {t.get_text() for t in a.texts} >= {"Normal", "Reverse", "Strike-slip", "N-SS", "SS"}
    assert a.get_legend() is not None
    x, y = M.kaverina([[0, 0, 90]])
    assert ax.collections[0].get_offsets()[0] is not None and y[0] > 0.9
    with pytest.raises(ValueError, match="kind"):
        plot_kaverina(e, kind="triangle")
    with pytest.raises(ValueError, match="0..90"):
        plot_kaverina(np.array([[100.0, 0, 0]]))
    assert len(plot_kaverina(np.array([[0.0, 0, 90]]), classes=False, labels=False).lines) == 1
