import re
import shutil
import subprocess

import pytest

from pituplots import slides


def test_new_writes_deck(tmp_path):
    d = slides.new(tmp_path / "talk", palette="harbor", title="VEGA", author="P. I.")
    for f in ("pres.tex", "beamerthemepitu.sty", "NOTES.md"):
        assert (d / f).is_file()
    assert (d / "figures").is_dir() and (d / "figs").is_dir()
    tex = (d / "pres.tex").read_text(encoding="utf-8")
    assert r"\usetheme[palette=harbor]{pitu}" in tex
    assert r"\title{VEGA}" in tex and r"\author{P. I.}" in tex
    assert "@" not in tex.replace("@{", "")
    assert not (d / "demo.tex").exists()


def test_new_keeps_existing(tmp_path):
    d = slides.new(tmp_path)
    (d / "pres.tex").write_text("mine")
    slides.new(tmp_path, palette="earth")
    assert (d / "pres.tex").read_text(encoding="utf-8") == "mine"
    slides.new(tmp_path, palette="earth", overwrite=True)
    assert "palette=earth" in (d / "pres.tex").read_text(encoding="utf-8")


def test_demo_palette(tmp_path):
    d = slides.new(tmp_path, palette="okabe", demo=True)
    assert r"\providecommand{\pal}{okabe}" in (d / "demo.tex").read_text(encoding="utf-8")
    assert (d / "figs" / "demo_figs.py").is_file()


def test_bad_palette(tmp_path):
    with pytest.raises(ValueError, match="palette"):
        slides.new(tmp_path, palette="neon")


def test_theme_defines_every_palette():
    sty = (slides.TEMPLATES / slides.THEME).read_text(encoding="utf-8")
    found = set(re.findall(r"\\def\\pitu@(\w+)\{\\pitu@def", sty))
    assert found == set(slides.PALETTES)


def test_update_theme(tmp_path):
    (tmp_path / slides.THEME).write_text("old")
    slides.update_theme(tmp_path)
    assert (tmp_path / slides.THEME).read_text(encoding="utf-8") == (slides.TEMPLATES / slides.THEME).read_text(encoding="utf-8")


def test_cli(tmp_path, capsys):
    slides.main(["new", str(tmp_path / "t"), "--palette", "vivid", "--demo"])
    assert "palette=vivid" in (tmp_path / "t" / "pres.tex").read_text(encoding="utf-8")
    assert str(tmp_path / "t") in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
@pytest.mark.parametrize("pal", slides.PALETTES)
def test_template_compiles(tmp_path, pal):
    d = slides.new(tmp_path, palette=pal, title="T")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "pres.tex"],
                       cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert (d / "pres.pdf").stat().st_size > 0
