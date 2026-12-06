import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import pituplots
from pituplots import Catalog, add_magnitude_key, add_panel_label, darkgrid, magnitude_sizer, plot_catalog, theme
from pituplots.stats import plot_curves, plot_density, plot_joint
from pituplots.style.palettes import cvd_distance, palette
from pituplots.style.themes import FONTS, load_theme

HERE = Path(pituplots.__file__).parent / "style" / "fonts"

NEW = ("journal", "report", "talk", "atlas", "mono", "darkgrid", "slate", "graphpaper", "hairline", "panel")


@pytest.mark.parametrize("font", list(FONTS))
def test_theme_fonts(font):
    with theme("house", font=font):
        fam = matplotlib.rcParams["font.family"]
        assert len(fam) == 2 and fam[0] != "Ubuntu"
        assert matplotlib.rcParams["mathtext.fontset"] == ("cm" if font == "lm_roman" else "custom")
        assert matplotlib.rcParams["pdf.fonttype"] == FONTS[font][1]
        t = plt.figure().text(0, 0, "x")
        assert matplotlib.font_manager.findfont(t.get_fontproperties()).startswith(str(HERE))


def test_font_and_size_scale_together():
    with theme("talk", size=16, font="lato"):
        assert matplotlib.rcParams["font.size"] == 16 and matplotlib.rcParams["xtick.major.size"] == pytest.approx(
            16 / 7 * 2)
        assert matplotlib.rcParams["font.family"][0] == "Lato"
    with pytest.raises(ValueError, match="font must be"):
        with theme("house", font="comic"):
            pass


def test_fonts_embed_in_pdf(tmp_path):
    for font, name in (("lm_roman", b"LMRoman10"), ("lato", b"Lato")):
        with theme("journal", font=font):
            fig = plt.figure()
            fig.add_subplot().set_title("Hazard $M_w$ 7")
            fig.savefig(tmp_path / f"{font}.pdf")
        pdf = (tmp_path / f"{font}.pdf").read_bytes()
        assert name in pdf and (b"/FontFile" in pdf or b"/Type3" in pdf)


def test_fonts_are_not_registered_on_import():
    code = ("import matplotlib.font_manager as fm, pituplots;"
            "print(any('pituplots' in f.fname for f in fm.fontManager.ttflist))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


@pytest.mark.parametrize("name", NEW)
def test_new_themes_are_transparent_unless_asked(name):
    with theme(name):
        assert matplotlib.rcParams["figure.facecolor"] in ("none", (0, 0, 0, 0))
    with theme(name, background="white"):
        assert matplotlib.rcParams["savefig.facecolor"] == "white"


def test_palette_reaches_families_and_cycle():
    t = load_theme("report")
    assert t["style"]["curves"]["colors"] == palette("harbor")
    assert t["rc"]["axes.prop_cycle"].by_key()["color"] == palette("harbor")
    assert t["rc"]["image.cmap"] == "pitu.tide"
    m = load_theme("mono")["rc"]["axes.prop_cycle"].by_key()
    assert m["linestyle"] == ["-", "--", "-.", ":"] and set(m["color"]) == {"black"}


def test_cycle_lengths_must_match(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("cycle:\n  color: [red, blue]\n  linestyle: ['-']\n")
    with pytest.raises(ValueError, match="one length"):
        load_theme(p)


@pytest.mark.parametrize("name, n", [("harbor", 6), ("vivid", 6), ("earth", 6), ("okabe", 8)])
def test_new_palettes(name, n):
    assert len(palette(name)) == n
    assert cvd_distance(palette(name)) >= 15


def test_cvd_distance_catches_red_green():
    assert cvd_distance(["#e15759", "#59a14f"]) < 5


def test_darkgrid_switch_and_minor_alpha():
    ax = plt.figure().add_subplot()
    ax.set_facecolor("red")
    assert darkgrid(ax, use=False).get_facecolor()[:3] == (1, 0, 0)
    darkgrid(ax, minor_alpha=0.6)
    assert ax.get_facecolor()[:3] != (1, 0, 0)
    with theme("journal"):
        a = plot_curves(np.array([0.5, 0.1, 0.01]), imls=[0.1, 0.5, 1])
        assert a.get_facecolor()[:3] == pytest.approx(matplotlib.colors.to_rgb(matplotlib.rcParams["axes.facecolor"]))


def test_panel_letters():
    ax = plt.figure().add_subplot()
    assert add_panel_label(ax, 1).get_text() == "b"
    with theme("journal"):
        assert add_panel_label(ax, 0).get_text() == "(a)"
    assert add_panel_label(ax, "Model A").get_text() == "Model A"


def events(n=60):
    rng = np.random.default_rng(0)
    return Catalog(rng.uniform(-72, -68, n), rng.uniform(-30, -20, n), rng.uniform(5, 200, n),
                   rng.uniform(4.5, 7.5, n), extra={"kind": np.where(np.arange(n) % 3, "a", "b")})


def faces(ax):
    return [c for c in ax.collections if len(c.get_offsets())]


def test_marker_styles():
    c = events()
    kw = {"coastline": False, "gridlines": False, "legend": False}
    ax = plot_catalog(c, marker_style="halo", **kw)
    assert faces(ax)[0].get_edgecolor()[0][:3] == pytest.approx((1, 1, 1))
    ax = plot_catalog(c, marker_style="ring", color_by="kind", **kw)
    assert all(len(f.get_facecolor()) == 0 or f.get_facecolor()[0][3] == 0 for f in faces(ax))
    ax = plot_catalog(c, marker_style="continuous", color_by="depth", **kw)
    assert faces(ax)[0].get_array() is not None
    ax = plot_catalog(c, color_by="kind", highlight="b", colors={"b": "red"}, **kw)
    f = faces(ax)
    assert f[0].get_facecolor()[0][:3] == pytest.approx(matplotlib.colors.to_rgb("#B8BCC4"))
    assert f[1].get_facecolor()[0][:3] == pytest.approx((1, 0, 0)) and f[1].get_zorder() > f[0].get_zorder()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["b", "other"]
    with theme("darkgrid"):
        ax = plot_catalog(c, **kw)
        assert faces(ax)[0].get_edgecolor()[0][:3] == pytest.approx((1, 1, 1))


def test_marker_style_errors():
    c = events()
    kw = {"coastline": False, "gridlines": False, "legend": False}
    with pytest.raises(ValueError, match="marker_style must"):
        plot_catalog(c, marker_style="blob", **kw)
    with pytest.raises(ValueError, match="numeric color_by"):
        plot_catalog(c, marker_style="continuous", color_by="kind", **kw)
    with pytest.raises(ValueError, match="needs color_by"):
        plot_catalog(c, marker_style="highlight", **kw)
    with pytest.raises(ValueError, match="no group"):
        plot_catalog(c, color_by="kind", highlight="z", **kw)


def test_magnitude_key():
    s = magnitude_sizer(4, size=2, growth=3.5)
    assert s([4, 5, 6]) == pytest.approx([2, 7, 24.5]) and s(3)[()] == pytest.approx(2)
    ax = plt.figure().add_subplot()
    lg = add_magnitude_key(ax, (5, 6, 7))
    hs = lg.legend_handles
    assert len(hs) == 3 and (hs[2].get_markersize() / hs[1].get_markersize()) ** 2 == pytest.approx(3.5)


def test_plot_density():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=500), rng.normal(size=500)
    ax = plot_density(x, y, gridsize=10)
    assert any(type(c).__name__ == "PolyCollection" for c in ax.collections) and len(ax.collections) == 2
    a = plt.figure().add_subplot()
    assert plot_density(x, y, ax=a, points=False, log=True, colorbar=False) is a and len(a.collections) == 1
    with pytest.raises(ValueError, match="values"):
        plot_density(x, y[:10])
    with pytest.raises(ValueError, match="finite"):
        plot_density([np.nan], [np.nan])


def test_plot_joint():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=300), rng.normal(size=300)
    ax = plot_joint(x, y)
    assert len(ax.child_axes) == 2 and ax.get_legend() is None
    a = plt.figure().add_subplot()
    g = np.where(x > 0, "pos", "neg")
    assert plot_joint(x, y, by=g, ax=a, bins=12, colors={"pos": "red"}) is a
    assert {t.get_text() for t in a.get_legend().get_texts()} == {"pos", "neg"}
    assert len(a.child_axes[0].patches) == 2
    with pytest.raises(ValueError, match="by has"):
        plot_joint(x, y, by=g[:5])
