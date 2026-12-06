"""Beamer slide kit: the ``pitu`` theme, a deck template and a layout demo."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

TEMPLATES = Path(__file__).parent / "templates"
PALETTES = ("cambridge", "harbor", "vivid", "earth", "okabe")
THEME = "beamerthemepitu.sty"


def new(folder, palette="cambridge", title="", author="", demo=False, overwrite=False):
    """Create a talk folder with the pitu beamer theme.

    Parameters
    ----------
    folder : str or Path
        Folder to create. It may exist, but files in it are kept unless ``overwrite``.
    palette : str
        One of ``cambridge``, ``harbor``, ``vivid``, ``earth``, ``okabe``.
    title, author : str
        Filled into the title page of ``pres.tex``.
    demo : bool
        Also copy ``demo.tex`` and ``figs/demo_figs.py``, which show every layout.
    overwrite : bool
        Replace existing files.

    Returns
    -------
    Path
        The talk folder, holding ``pres.tex``, ``beamerthemepitu.sty``, ``NOTES.md``,
        ``figures/`` and ``figs/``.
    """
    if palette not in PALETTES:
        raise ValueError(f"palette must be one of {PALETTES}, got {palette!r}")
    d = Path(folder)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / "figs").mkdir(exist_ok=True)
    files = {THEME: (TEMPLATES / THEME).read_text(encoding="utf-8"), "NOTES.md": (TEMPLATES / "NOTES.md").read_text(encoding="utf-8"),
             "pres.tex": (TEMPLATES / "pres.tex").read_text(encoding="utf-8").replace("@PALETTE@", palette)
             .replace("@TITLE@", title).replace("@AUTHOR@", author)}
    if demo:
        files["demo.tex"] = (TEMPLATES / "demo.tex").read_text(encoding="utf-8").replace(
            r"\providecommand{\pal}{cambridge}", rf"\providecommand{{\pal}}{{{palette}}}")
        files["figs/demo_figs.py"] = (TEMPLATES / "figs" / "demo_figs.py.tmpl").read_text(encoding="utf-8")
    for k, v in files.items():
        p = d / k
        if overwrite or not p.exists():
            p.write_text(v, encoding="utf-8")
    return d


def update_theme(folder):
    """Copy the packaged ``beamerthemepitu.sty`` over the one in ``folder``.

    Parameters
    ----------
    folder : str or Path
        A talk folder made by :func:`new`.

    Returns
    -------
    Path
        The updated theme file.
    """
    p = Path(folder) / THEME
    shutil.copyfile(TEMPLATES / THEME, p)
    return p


def main(argv=None):
    """Command line: ``pituplots-slides new <folder> [--palette harbor] [--demo] [--build]``."""
    a = argparse.ArgumentParser(prog="pituplots-slides", description="Beamer talks in the pitu style.")
    sub = a.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a talk folder")
    n.add_argument("folder")
    n.add_argument("--palette", default="cambridge", choices=PALETTES)
    n.add_argument("--title", default="")
    n.add_argument("--author", default="")
    n.add_argument("--demo", action="store_true", help="add demo.tex with every layout")
    n.add_argument("--build", action="store_true", help="with --demo: make its figures and run latexmk")
    n.add_argument("--overwrite", action="store_true")
    u = sub.add_parser("update", help="refresh beamerthemepitu.sty in a talk folder")
    u.add_argument("folder")
    o = a.parse_args(argv)

    if o.cmd == "update":
        print(update_theme(o.folder))
        return
    d = new(o.folder, o.palette, o.title, o.author, o.demo, o.overwrite)
    print(d)
    if o.demo and o.build:
        subprocess.run([sys.executable, "figs/demo_figs.py"], cwd=d, check=True)
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "demo.tex"], cwd=d, check=True)
