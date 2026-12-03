import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pituplots.stats import binned, plot_coverage, plot_residual_hist, plot_residuals


@pytest.fixture
def res(data):
    return pd.read_csv(data / "gmm/residuals.csv")


def test_binned():
    x, y = np.r_[1, 1.1, 1.2, 5, 5.1, 9], np.r_[1, 2, 3, 4, 6, 7]
    b = binned(x, y, bins=[0, 2, 6, 10])
    assert list(b.n) == [3] and b["mean"].iloc[0] == 2 and b.se.iloc[0] == pytest.approx(1 / np.sqrt(3))
    b = binned(x, y, bins=[0, 2, 6, 10], min_count=1)
    assert list(b.n) == [3, 2, 1] and np.isnan(b.se.iloc[2])
    assert binned([], [], bins=4).empty
    assert len(binned(np.r_[1, 10, 100, np.nan], np.r_[0, 0, 0, 1], bins=2, min_count=1, log=True)) == 2
    with pytest.raises(ValueError, match="ascending"):
        binned(x, y, bins=[2, 1])


def test_coverage(res):
    rec = res.drop_duplicates("record")
    ax = plot_coverage(rec, measured="vs30measured")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Vs30 inferred", "Vs30 measured"]
    assert ax.get_xscale() == "log" and "events" not in ax.get_title()
    a = plt.figure().add_subplot()
    assert plot_coverage(res.rename(columns={"event": "event_id"}), ax=a, by="model", xscale="linear") is a
    assert "events" in a.get_title() and a.get_xscale() == "linear" and len(a.collections) == 2
    with pytest.raises(ValueError, match="no column"):
        plot_coverage(rec, x="rjb")
    with pytest.raises(TypeError):
        plot_coverage(np.ones((3, 2)))


def test_residuals(res):
    ax = plot_residuals(res[res.model == "A"], y="dw", bins=6)
    assert len(ax.collections) >= 2 and ax.get_legend() is None
    assert [t.get_text() for t in ax.get_xticklabels() if t.get_text()][:1] != ["$\\mathdefault{10^{1}}$"]
    a = plt.figure().add_subplot()
    assert plot_residuals(res, ax=a, x="mw", y="db", by="model", bins=[5, 6, 7, 9], labels={"A": "first"}) is a
    assert [t.get_text() for t in a.get_legend().get_texts()] == ["first", "B"]
    few = res[res.model == "A"].iloc[:4]
    ax = plot_residuals(few, x="mw", bins=[5, 6, 7, 9], min_count=3)
    assert len(ax.containers) == 1
    with pytest.raises(ValueError, match="above 0"):
        plot_residuals(res.assign(rrup=-1.0))
    with pytest.raises(ValueError, match="xscale"):
        plot_residuals(res, xscale="sqrt")
    with pytest.raises(ValueError, match="no column"):
        plot_residuals(res, y="delta")


def test_residual_hist(res):
    ax = plot_residual_hist(res, by="model")
    assert len(ax.patches) == 2 and "mean / sd" in ax.texts[0].get_text()
    a = plt.figure().add_subplot()
    assert plot_residual_hist(res.z.to_numpy(), ax=a, normal=False, stats=False, bins=np.linspace(-3, 3, 13)) is a
    assert not a.collections and not a.texts and a.get_xlim() == (-3, 3)
    assert plot_residual_hist(np.array([0.5])).texts[0].get_text().endswith("nan")
    with pytest.raises(ValueError, match="needs a table"):
        plot_residual_hist(res.z.to_numpy(), by="model")
