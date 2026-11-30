import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pituplots import PituplotsWarning
from pituplots.io import read_csv, read_datastore
from pituplots.stats import plot_uhs
from pituplots.stats.hazard import period

try:
    import h5py
except ImportError:
    h5py = None
hdf5 = pytest.mark.skipif(h5py is None, reason="needs the [hdf5] extra")


def write_ds(path, imts, n=2, top=3.0):
    lv = np.logspace(-3, np.log10(top), 20)
    c = np.exp(-np.outer(np.arange(1, n + 1), 1 / (np.ones(len(imts)))))[:, :, None] * np.exp(-lv / 0.3)
    with h5py.File(path, "w") as f:
        f["oqparam"] = json.dumps({"hazard_imtls": {k: list(lv) for k in imts}, "investigation_time": 1.0})
        f["sitecol/lon"], f["sitecol/lat"], f["sitecol/sids"] = np.arange(n) * 1.0, np.zeros(n), np.arange(n)
        f["hcurves-stats"] = c[:, None]
        f["hcurves-stats"].attrs["json"] = json.dumps({"stat": ["mean"]})
    return path


def csv(tmp_path):
    p = tmp_path / "uhs-mean_1.csv"
    p.write_text("#,,,,\"generated_by='x', kind='mean', investigation_time=50.0\"\n"
                 "lon,lat,0.100000~PGA,0.100000~SA(1.0),0.020000~PGA,0.020000~SA(1.0)\n"
                 "1.0,2.0,0.3,0.2,0.6,0.4\n3.0,4.0,0.1,0.05,0.2,0.1\n")
    return read_csv(p)


def test_period():
    assert period("PGA") == 0 and period("SA(0.2)") == 0.2 and period("SA(1e-1)") == 0.1
    with pytest.raises(ValueError, match="no spectral period"):
        period("PGV")


@hdf5
def test_datastore(data):
    oq = read_datastore(data / "uhs/datastore.hdf5")
    ax = plot_uhs(oq)
    assert len(ax.lines) == 2 * 2 and all(len(ln.get_xdata()) == 6 for ln in ax.lines)
    assert ax.lines[0].get_xdata()[0] == 0 and np.all(np.diff(ax.lines[0].get_xdata()) > 0)
    y1, y2 = ax.lines[0].get_ydata(), ax.lines[1].get_ydata()
    assert np.all(y2 >= y1) and np.all(y1 > 0)
    a = plt.figure().add_subplot()
    assert plot_uhs(oq, ax=a, sites=[1], poes=[0.1], imts=["SA(1.0)", "PGA"]) is a
    assert len(a.lines) == 1 and list(a.lines[0].get_xdata()) == [0, 1]
    ax = plot_uhs(oq, poes=[0.1], xscale="log", labels=["x", "y"])
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "PGA"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["x", "y"]


@hdf5
def test_one_period_and_warning(tmp_path):
    oq = read_datastore(write_ds(tmp_path / "a.hdf5", ["SA(0.5)"]))
    ax = plot_uhs(oq, poes=[0.1], window=None)
    assert len(ax.lines[0].get_xdata()) == 1 and ax.lines[0].get_marker() == "o"
    oq = read_datastore(write_ds(tmp_path / "b.hdf5", ["PGA", "SA(1.0)"], top=0.01))
    with pytest.warns(PituplotsWarning, match="top level"):
        plot_uhs(oq, poes=[0.1], window=1)


@hdf5
def test_errors(data, tmp_path):
    oq = read_datastore(data / "uhs/datastore.hdf5")
    with pytest.raises(ValueError, match="no IMT"):
        plot_uhs(oq, imts=["SA(3.0)"])
    with pytest.raises(ValueError, match="labels"):
        plot_uhs(oq, labels=["a"])
    with pytest.raises(ValueError, match="out of range"):
        plot_uhs(oq, sites=[5])
    with pytest.raises(ValueError, match="xscale"):
        plot_uhs(oq, xscale="sqrt")
    with pytest.raises(ValueError, match="no spectral period"):
        plot_uhs(read_datastore(write_ds(tmp_path / "c.hdf5", ["PGA", "PGV"])))
    with pytest.raises(TypeError):
        plot_uhs(np.ones(3))


def test_csv(tmp_path):
    d = csv(tmp_path)
    ax = plot_uhs(d)
    assert len(ax.lines) == 4 and list(ax.lines[0].get_ydata()) == [0.3, 0.2]
    assert "10% in 50 yr" in ax.lines[0].get_label()
    ax = plot_uhs(d, poes=[0.02], sites=[(3.0, 4.0)])
    assert list(ax.lines[0].get_ydata()) == [0.2, 0.1]
    with pytest.raises(ValueError, match="no PoE"):
        plot_uhs(d, poes=[0.5])
    with pytest.raises(ValueError, match="no IMT"):
        plot_uhs(d, imts=["SA(0.2)"])
