import argparse
import asyncio
from pathlib import Path

import numpy as np

from pituplots.errors import need
from pituplots.io.catalogs import load_config, read_catalog
from pituplots.layers import add_layers
from pituplots.scene import (WIDTHS, Picker, add_catalogs, add_section, animate, degrees, facing, full_bounds,
                              on_wheel, plot_catalog_3d, remove_section, screenshot, set_catalog, set_look, show_events,
                              to_lonlat, view_section)
from pituplots.style.defaults import resolve

CMAPS = ["viridis", "magma_r", "plasma", "cividis", "turbo", "RdYlBu_r", "Spectral_r", "Greys"]
SIZES = ["magnitude", "true size", "uniform"]
MODES = ["all", "range", "sliding", "cumulative"]
VIEWS = {"iso": ("mdi-cube-outline", "oblique"), "map": ("mdi-map-outline", "map view"),
         "ew": ("mdi-arrow-left-right", "facing E-W"), "ns": ("mdi-arrow-up-down", "facing N-S")}
ACCENT = "#d62728"
VUETIFY = {"theme": {"defaultTheme": "light", "themes": {
    "light": {"colors": {"primary": "#2f5d8a", "secondary": "#5c6b7a", "error": "#d62728", "background": "#f5f6f8",
                         "surface": "#ffffff"}},
    "dark": {"colors": {"primary": "#8ab4dc", "secondary": "#a3b1bf", "error": "#ff6b6b", "background": "#14171c",
                        "surface": "#1d2128"}}}},
    "defaults": {"VSelect": {"density": "compact", "hideDetails": True, "variant": "outlined"},
                 "VTextField": {"density": "compact", "hideDetails": True, "variant": "outlined"},
                 "VSlider": {"density": "compact", "hideDetails": True, "color": "primary"},
                 "VRangeSlider": {"density": "compact", "hideDetails": True, "color": "primary"},
                 "VSwitch": {"density": "compact", "hideDetails": True, "color": "primary"},
                 "VCheckbox": {"density": "compact", "hideDetails": True, "color": "primary"},
                 "VBtn": {"variant": "tonal"}}}
CARD = ("background: rgba(var(--v-theme-surface), .92); color: rgb(var(--v-theme-on-surface)); "
        "border: 1px solid rgba(var(--v-border-color), var(--v-border-opacity)); border-radius: 6px; "
        "box-shadow: 0 1px 4px rgba(0,0,0,.18); pointer-events: none")


def columns(cat):
    """Columns a scene can be coloured by: numbers, times, and text with up to 40 values."""
    out = ["depth", "z"] + ["mag"] * (cat.mag is not None) + ["time"] * (cat.time is not None)
    for k, v in cat.extra.items():
        v = np.asarray(v)
        if v.dtype.kind in "fiu" or len(np.unique(v.astype(str))) <= 40:
            out.append(str(k))
    return out


def build_app(cat, config=None, name="pituplots", title=None, label="catalog"):
    """A trame app around a 3D scene of a catalog.

    The left panel sets colour, size, opacity, view, the
    config's layers (shown and opacity), filters and a section; the
    right panel shows the clicked event and the flags. Hover shows a label,
    click selects, and the flag button or space flags.

    Parameters
    ----------
    cat : Catalog
    config : str, Path or dict, optional
        Its ``scene`` section sets the first state and the style; its
        ``catalogs`` are drawn too (see ``add_catalogs``), each with its own
        visibility and opacity, cut by the section and the time window. They
        keep their colour; the size panel sizes them all alike, from the
        magnitude range of all catalogs.
    name : str
        Server name; one app per name in a process.
    title : str, optional
    label : str
        Name of ``cat`` in the catalogs panel.

    Returns
    -------
    trame_server.Server
        Start it with ``server.start()``. ``server.plotter`` is the scene.
    """
    need("trame", "app"), need("trame_vtk", "app"), need("trame_vuetify", "app")
    from trame.app import asynchronous, get_server
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout
    from trame.widgets import html, vtk as vtkw, vuetify3 as v3

    sc = dict(load_config(config).get("scene") or {})
    hover, ids = sc.pop("hover", None), sc.pop("id", None)
    fixed = {k: sc.pop(k) for k in ("unit", "projection") if k in sc}
    first = {k: sc.pop(k) for k in ("color_by", "z_exag", "true_size", "size_by", "view", "dark") if k in sc}
    sc.pop("size", None)
    style = sc
    st = resolve("scene", **style)
    server = get_server(name, client_type="vue3")
    s, ctrl = server.state, server.controller
    opts = columns(cat) + ["none"]
    if "color_by" in first and first["color_by"] is None:
        first["color_by"] = "none"
    s.update({"options": opts, "cmaps": CMAPS, "sizes": SIZES, "hover": "", "event": [], "event_title": "",
              "flagged": False, "flags": [], "flag_headers": [], "path": "flags.csv", "shot": "scene.png", "page": "scene.html",
              "message": "", "show_message": False, "dark": bool(first.get("dark", False)), "panel": True,
              "color_by": first.get("color_by", "depth") if first.get("color_by", "depth") in opts else opts[0],
              "cmap": st["cmap"], "opacity": st["opacity"],
              "size_mode": "true size" if first.get("true_size") else
              ("uniform" if "size_by" in first and first["size_by"] is None else "magnitude"),
              "px": list(st["size"])})

    # filter state
    n = len(cat)
    mag = cat.mag if cat.mag is not None else np.full(n, np.nan)
    lim = [float(np.floor(np.nanmin(mag) * 10) / 10), float(np.ceil(np.nanmax(mag) * 10) / 10)] if np.isfinite(
        mag).any() else [0.0, 1.0]
    texts = [k for k in opts if k in cat.extra and np.asarray(cat.extra[k]).dtype.kind not in "fiu"]
    rows = (cat.extra[ids].astype(str) if ids in cat.extra else np.arange(n).astype(str))
    days = (cat.time.astype("datetime64[ms]").astype("int64") / 86400e3 if cat.time is not None
            else np.full(n, np.nan))
    days[np.isnat(cat.time) if cat.time is not None else slice(None)] = np.nan
    tl = [float(np.floor(np.nanmin(days))), float(np.ceil(np.nanmax(days)))] if np.isfinite(days).any() else [0., 1.]
    tf = 365.2425 if tl[1] - tl[0] > 20 * 365.2425 else 1.0
    s.update({"mag_lim": lim, "mag_range": list(lim), "has_mag": cat.mag is not None, "cat_cols": texts,
              "cat_col": texts[0] if texts else None, "cat_values": [], "cat_keep": [], "search": "",
              "flagged_only": False, "shown": f"{n} of {n} events", "has_time": bool(np.isfinite(days).any()),
              "t_lim": tl, "t_range": list(tl), "t_end": tl[1], "t_len": max(1.0, round((tl[1] - tl[0]) / tf / 20)),
              "t_step": max(1.0, round((tl[1] - tl[0]) / tf / 100)), "t_unit": "yr" if tf > 1 else "d",
              "t_fade": False, "t_mode": "all", "t_label": "",
              "playing": False, "movie": "scene.mp4", "hist": ""})
    p = plot_catalog_3d(cat, color_by=None if s.color_by == "none" else s.color_by, z_exag=first.get("z_exag", 1.0),
                        view=first.get("view", "iso"), true_size=s.size_mode == "true size",
                        size_by=None if s.size_mode == "uniform" else "mag", pick=False, off_screen=True, name=label,
                        **fixed, **style)
    base = Path(config).parent if isinstance(config, (str, Path)) else None
    add_catalogs(p, load_config(config).get("catalogs"), base, pick=False)
    add_layers(p, load_config(config).get("layers") or [], base)
    cs = p._pituplots["catalogs"]
    xs = [(len(c), c.mag, None if c.time is None else c.time.astype("datetime64[ms]").astype("int64") / 86400e3)
          for c in (e["catalog"] for e in cs[1:])]
    mags = np.concatenate([mag, *[m for _, m, _ in xs if m is not None]])
    if np.isfinite(mags).any():
        lim[:] = [float(np.floor(np.nanmin(mags) * 10) / 10), float(np.ceil(np.nanmax(mags) * 10) / 10)]
        s.update({"mag_lim": list(lim), "mag_range": list(lim), "has_mag": True})
    s.update({"cats": [{"name": e["name"], "color": e["color"] or "", "n": len(e["catalog"])} for e in cs],
              **{f"cv{i}": True for i in range(len(cs))},
              **{f"co{i}": e["parts"][0]["opacity"] for i, e in enumerate(cs) if i}})
    names = list(p._pituplots["layers"])
    s.update({"layer_names": names, **{f"lv{i}": True for i in range(len(names))},
              **{f"lo{i}": float(p._pituplots["layers"][ln]["actor"].prop.opacity) for i, ln in enumerate(names)}})
    pk = p._pituplots["picker"] = Picker(p, hover, ids, events=False)
    server.plotter, down = p, {}
    fb = np.array(full_bounds(p), float)
    diag = float(np.hypot(fb[1] - fb[0], fb[3] - fb[2])) or 1.0
    mid = np.array([(fb[0] + fb[1]) / 2, (fb[2] + fb[3]) / 2])
    s.update({"sec_on": False, "sec_draw": False, "sec_az": 90.0, "sec_pos": 0.0, "sec_width": round(0.05 * diag, 3),
              "sec_lim": round(diag / 2, 3), "sec_wmax": round(diag / 4, 3), "sec_step": diag / 500,
              "unit": p._pituplots["unit"]})

    # scene
    def draw():
        cam = p.camera_position
        kw = {**style, "cmap": s.cmap, "opacity": s.opacity, "size": tuple(s.px)}
        for i in range(len(cs)):
            e = cs.pop(i)
            for g in e["parts"]:
                p.remove_actor(g["actor"])
            if e["bar"] in p.scalar_bars:
                p.remove_scalar_bar(e["bar"])
            m = e["catalog"].mag is not None
            sz = {"true_size": s.size_mode == "true size" and m, "mag_lim": tuple(lim) if s.has_mag else None,
                  "size_by": "mag" if s.size_mode != "uniform" and m else None, "pick": False}
            if i:
                plot_catalog_3d(e["catalog"], plotter=p, colorbar=False,
                                **{**sz, "size": tuple(s.px), **e["kw"], "opacity": s[f"co{i}"]})
                cs[-1]["kw"] = e["kw"]
            else:
                p.remove_legend()
                plot_catalog_3d(cat, plotter=p, color_by=None if s.color_by == "none" else s.color_by, name=label,
                                **sz, **fixed, **kw)
            cs.insert(i, cs.pop())
            set_catalog(p, i, visible=s[f"cv{i}"])
        down.pop("xk", None)
        s.cats = [{**s.cats[0], "color": cs[0]["color"] or ""}, *s.cats[1:]]
        p.camera_position = cam
        p._pituplots["picker"] = pk
        pk.markers()
        cut()
        apply()

    # filters
    def date(d):
        return str(np.datetime64(int(round(d)), "D"))

    def when():
        if s.t_mode == "all" or not s.has_time:
            return np.ones(n, bool), None
        lo, hi = {"range": s.t_range, "sliding": [s.t_end - s.t_len * tf, s.t_end], "cumulative": [tl[0] - 1, s.t_end]}[
            s.t_mode]
        return (days > lo) & (days <= hi) | ((days == lo) & (s.t_mode == "range")), (lo, hi)

    def where(time=True):
        keep = np.ones(n, bool)
        if cat.mag is not None and list(s.mag_range) != lim:
            keep &= (mag >= s.mag_range[0] - 1e-9) & (mag <= s.mag_range[1] + 1e-9)
        if s.cat_col and len(s.cat_keep) != len(s.cat_values):
            keep &= np.isin(np.asarray(cat.extra[s.cat_col]).astype(str), s.cat_keep)
        if s.flagged_only:
            keep &= np.isin(np.arange(n), [r for i, r in pk.flags if i == 0])
        return keep & when()[0] if time else keep

    def histogram(span):
        if not s.has_time:
            return ""
        h, e = np.histogram(days[np.isfinite(days)], 120, range=tl)
        w, top = 1000, max(h.max(), 1)
        bars = "".join(f'<rect x="{i * w / 120:.1f}" y="{40 - 40 * c / top:.1f}" width="{w / 120 - 1:.1f}" '
                       f'height="{40 * c / top:.1f}" fill="#8593a6"/>' for i, c in enumerate(h) if c)
        x = [(v - tl[0]) / (tl[1] - tl[0] or 1) * w for v in span] if span else None
        box = (f'<rect x="{max(x[0], 0):.1f}" y="0" width="{max(min(x[1], w) - max(x[0], 0), 2):.1f}" height="40" '
               f'fill="{ACCENT}" fill-opacity="0.2"/>') if x else ""
        return f'<svg viewBox="0 0 {w} 40" preserveAspectRatio="none" style="width:100%;height:40px">{bars}{box}</svg>'

    def layer(**_):
        for i, ln in enumerate(names):
            a = p._pituplots["layers"].get(ln, {}).get("actor")
            if a is not None:
                a.SetVisibility(bool(s[f"lv{i}"]))
                a.prop.opacity = float(s[f"lo{i}"])
                for t in p._pituplots["layers"][ln].get("types", []):
                    p.actors[f"{ln}_{t}"].SetVisibility(bool(s[f"lv{i}"]))
        ctrl.view_update()

    if names:
        s.change(*[f"l{c}{i}" for i in range(len(names)) for c in "vo"])(layer)

    # mini-map of the section, in scene x and -y so north is up
    pad = 0.05 * diag
    box = f"{fb[0] - pad:.6g} {-fb[3] - pad:.6g} {fb[1] - fb[0] + 2 * pad:.6g} {fb[3] - fb[2] + 2 * pad:.6g}"
    mw = 170
    mh = int(min(mw * (fb[3] - fb[2] + 2 * pad) / (fb[1] - fb[0] + 2 * pad), 220))
    svg = f'<svg viewBox="{box}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">{{}}</svg>'
    line = 'fill="none" vector-effect="non-scaling-stroke" stroke-linecap="round"'

    def background():
        xy = np.vstack([e["points"][:, :2] for e in p._pituplots["catalogs"]])
        xy = xy[np.random.default_rng(0).permutation(len(xy))[:3000]]
        dots = "".join(f"M{x:.5g} {-y:.5g}h0" for x, y in xy)
        segs = ""
        for v in p._pituplots["layers"].values():
            m = v.get("mesh")
            if v["kind"] == "shapes" and m is not None and m.n_lines:
                c = m.lines.reshape(-1, 3)[:, 1:]
                c = c[:: max(1, len(c) // 4000)]
                segs += "".join(f"M{a[0]:.5g} {-a[1]:.5g}L{b[0]:.5g} {-b[1]:.5g}" for a, b in m.points[c][:, :, :2])
        return svg.format(f'<path d="{segs}" stroke="currentColor" stroke-opacity="0.6" stroke-width="0.8" {line}/>'
                          f'<path d="{dots}" stroke="#8593a6" stroke-width="2" {line}/>')

    def minimap(c, a):
        n, t = np.array([np.cos(a), -np.sin(a)]), np.array([np.sin(a), np.cos(a)])
        q = [c + sn * s.sec_width * n + st_ * diag * t for sn, st_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        band = " ".join(f"{x:.5g},{-y:.5g}" for x, y in q)
        e = [c - diag * t, c + diag * t]
        s.map_sec = svg.format(f'<polygon points="{band}" fill="{ACCENT}" fill-opacity="0.25"/>'
                               f'<path d="M{e[0][0]:.5g} {-e[0][1]:.5g}L{e[1][0]:.5g} {-e[1][1]:.5g}" '
                               f'stroke="{ACCENT}" stroke-width="1.5" {line}/>')
        ll = to_lonlat(p, [c[0]], [c[1]])
        s.sec_label = (f"{degrees(ll[1][0], 0.01, 'SN')} {degrees(ll[0][0], 0.01, 'WE')}, " if ll else "") + \
            f"strike {s.sec_az:.0f}°, ±{s.sec_width:.3g} {s.unit}"

    def cut():
        if s.sec_on:
            a = np.radians(s.sec_az)
            c = mid + s.sec_pos * np.array([np.cos(a), -np.sin(a)])
            add_section(p, c, s.sec_az, s.sec_width)
            if facing(p):
                p.actors["section"].SetVisibility(False)
            minimap(c, a)
        else:
            remove_section(p)

    @s.change("sec_on", "sec_az", "sec_pos", "sec_width")
    def section(**_):
        cut()
        apply()

    def step(k, face=True):
        if not s.sec_on:
            return
        if face and not facing(p):
            view_section(p)
        a = np.radians(s.sec_az)
        n = np.array([np.cos(a), -np.sin(a), 0.0])
        new = float(np.clip(s.sec_pos + 2 * s.sec_width * k, -s.sec_lim, s.sec_lim))
        pos, focal, up = p.camera_position
        p.camera_position = [np.add(pos, (new - s.sec_pos) * n), np.add(focal, (new - s.sec_pos) * n), up]
        with s:
            s.sec_pos = new

    on_wheel(p, step)

    def face():
        if s.sec_on:
            view_section(p)
            ctrl.view_update()

    def apply(push=True, **_):
        keep = where()
        span = when()[1]
        alpha = None
        if s.t_fade and span is not None and s.t_mode in ("sliding", "cumulative"):
            lo = max(span[0], tl[0])
            alpha = np.nan_to_num(np.clip(0.1 + 0.9 * (days - lo) / max(span[1] - lo, 1e-9), 0.1, 1))
        k = show_events(p, keep, alpha=alpha)
        if down.get("xk") != (tuple(s.mag_range), span):
            down["xk"] = (tuple(s.mag_range), span)
            for i, (k, mg, d) in enumerate(xs, 1):
                w = np.ones(k, bool)
                if mg is not None and list(s.mag_range) != lim:
                    w &= (mg >= s.mag_range[0] - 1e-9) & (mg <= s.mag_range[1] + 1e-9)
                if span is not None and d is not None:
                    w &= (d > span[0]) & (d <= span[1])
                show_events(p, w, i)
        s.shown = f"{k} of {n} events"
        s.t_label = "" if span is None else f"{date(max(span[0], tl[0]))} to {date(span[1])}"
        s.hist = histogram(span)
        if s.sec_on:
            s.shown += " in the section"
        if push:
            ctrl.view_update()

    @s.change("mag_range", "cat_keep", "flagged_only", "t_mode", "t_range", "t_end", "t_len", "t_fade")
    def refilter(**_):
        apply()

    @s.change("cat_col")
    def categories(cat_col, **_):
        v = sorted(set(np.asarray(cat.extra[cat_col]).astype(str))) if cat_col else []
        s.cat_values, s.cat_keep = v, list(v)

    def search():
        hit = np.flatnonzero(rows == str(s.search).strip())
        if not hit.size:
            note(f"no event {s.search!r}")
            return
        e = p._pituplots["catalogs"][0]
        j = np.searchsorted(e["index"], hit[0])
        if j >= len(e["index"]) or e["index"][j] != hit[0]:
            note(f"event {s.search!r} has no coordinates")
            return
        event((0, int(hit[0])))
        p.set_focus(e["points"][j])
        ctrl.view_update()

    def play():
        s.playing = not s.playing
        if s.playing:
            if s.t_mode not in ("sliding", "cumulative"):
                s.t_mode = "sliding"
            asynchronous.create_task(run())

    async def run():
        while s.playing:
            with s:
                nxt = s.t_end + s.t_step * tf
                s.t_end = nxt if nxt <= tl[1] else tl[0] + (s.t_len if s.t_mode == "sliding" else s.t_step) * tf
            await asyncio.sleep(0.3)

    def movie():
        mode = s.t_mode if s.t_mode in ("sliding", "cumulative") else "sliding"
        k = animate(p, s.movie, step=f"{s.t_step * tf:.6g}D", length=f"{s.t_len * tf:.6g}D" if mode == "sliding" else None,
                    start=date(tl[0]), end=date(tl[1]), where=where(time=False), fading=s.t_fade)
        apply()
        note(f"{k} frames written to {Path(s.movie).resolve()}")

    def event(hit):
        pk.select(hit)
        s.event = [] if hit is None else [[k, v] for k, v in pk.fields(hit).items()]
        s.event_title = "" if hit is None else pk.title(hit)
        s.flagged = hit is not None and hit in pk.flags

    def flags():
        t = pk.table()
        s.flags = t.astype(str).to_dict("records")
        s.flag_headers = [{"title": c, "key": c} for c in t.columns if c != "catalog"]
        s.flagged = pk.selected is not None and pk.selected in pk.flags

    @s.change("color_by", "cmap", "size_mode", "px")
    def restyle(**_):
        draw()

    @s.change("opacity")
    def fade(opacity, **_):
        set_catalog(p, 0, opacity=opacity)
        ctrl.view_update()

    def catalogs(**_):
        for i in range(len(cs)):
            set_catalog(p, i, opacity=s[f"co{i}"] if i else None, visible=s[f"cv{i}"])
        ctrl.view_update()

    s.change(*[f"cv{i}" for i in range(len(cs))], *[f"co{i}" for i in range(1, len(cs))])(catalogs)

    @s.change("dark")
    def look(dark, **_):
        set_look(p, dark)
        ctrl.view_update()

    def view(v):
        {"iso": p.view_isometric, "map": p.view_xy, "ew": p.view_xz, "ns": p.view_yz}[v]()
        p.camera.parallel_projection = v != "iso"
        p.reset_camera()
        ctrl.view_update()

    # picking
    def move(pos):
        if "pos" in down:
            return
        hit = pk.at(pos["x"], pos["y"])
        pk.last = hit
        s.hover = "" if hit is None else pk.text(hit, pk.hover)

    def press(pos):
        down["pos"] = pos

    def release(pos):
        d = down.pop("pos", None)
        if d is not None and abs(pos["x"] - d["x"]) + abs(pos["y"] - d["y"]) <= 3:
            if s.sec_draw:
                corner(pos)
            else:
                event(pk.at(pos["x"], pos["y"]))
            ctrl.view_update()

    def draw_line():
        down["line"] = []
        s.sec_draw = True
        note("section: click two points on the map")

    def corner(pos):
        from vtkmodules.vtkRenderingCore import vtkWorldPointPicker

        wp = vtkWorldPointPicker()
        wp.Pick(pos["x"], pos["y"], 0, p.renderer)
        down.setdefault("line", []).append(np.array(wp.GetPickPosition()[:2]))
        if len(down["line"]) < 2:
            return
        a, b = down.pop("line")
        if np.hypot(*(b - a)) == 0:
            s.sec_draw = False
            return
        az = float(np.degrees(np.arctan2(*(b - a))) % 180)
        r = np.radians(az)
        with s:
            s.sec_draw, s.sec_on, s.sec_az = False, True, round(az, 1)
            s.sec_pos = float(np.clip(((a + b) / 2 - mid) @ np.array([np.cos(r), -np.sin(r)]), -s.sec_lim, s.sec_lim))
        if "section" not in p._pituplots:
            section()
        view_section(p)

    def widen(k):
        if not s.sec_on:
            return
        if k is None:
            w = [round(f * diag, 3) for f in WIDTHS]
            s.sec_width = next((x for x in w if x > s.sec_width * 1.001), w[0])
        else:
            s.sec_width = float(np.clip(s.sec_width * k, s.sec_step, s.sec_wmax))

    def toggle(hit=None):
        hit = hit or pk.selected
        if hit is not None:
            pk.toggle(hit)
            flags()
            apply() if s.flagged_only else ctrl.view_update()

    def key(k):
        if k == " ":
            toggle(pk.last)
        elif k in ("[", "]", "PageUp", "PageDown"):
            step(1 if k in ("]", "PageDown") else -1)
        elif k in (",", "."):
            widen(0.5 if k == "," else 2)
        elif k == "g":
            widen(None)
        elif k == "d":
            draw_line()

    def clear():
        pk.flags.clear()
        pk.markers()
        flags()
        apply()

    def note(text):
        s.message, s.show_message = text, True

    def export():
        note(f"{len(pk.flags)} flags written to {Path(pk.export(s.path)).resolve()}")

    def shot():
        screenshot(p, s.shot, scale=2)
        note(f"screenshot written to {Path(s.shot).resolve()}")

    def page():
        from trame_vtk.tools.vtksz2html import write_html

        data = vtkw.VtkLocalView(p.ren_win, trame_server=server).export(format="zip")
        with open(s.page, "w") as f:
            write_html(data, f)
        note(f"static scene written to {Path(s.page).resolve()} ({Path(s.page).stat().st_size / 1e6:.1f} MB)")

    # layout
    def head(text, icon):
        with html.Div(classes="d-flex align-center text-overline text-medium-emphasis mt-3 mb-1",
                      style="line-height: 1.6"):
            v3.VIcon(icon, size="small", classes="mr-2")
            html.Span(text)

    def value(text):
        with v3.Template(v_slot_append=True):
            html.Span(text, classes="text-caption text-medium-emphasis", style="min-width: 44px; text-align: right")

    with SinglePageWithDrawerLayout(server, theme=("dark ? 'dark' : 'light'",), vuetify_config=VUETIFY) as layout:
        layout.footer.hide()
        layout.toolbar.density = "compact"
        layout.toolbar.elevation = 0
        layout.toolbar.border = "b"
        layout.title.set_text(title or f"pituPLOTS 3D · {len(cat)} events")
        layout.title.classes = "text-subtitle-1"
        with layout.toolbar:
            html.Div("{{ shown }}", classes="text-caption text-medium-emphasis mr-4")
            v3.VBtn(icon="mdi-camera-outline", variant="text", size="small", click=shot, title="screenshot")
            v3.VBtn(icon=("dark ? 'mdi-weather-sunny' : 'mdi-weather-night'",), variant="text", size="small",
                    click="dark = !dark", title="light or dark")
            v3.VBtn(icon="mdi-dock-right", variant="text", size="small", click="panel = !panel",
                    title="event panel", classes="mr-1")
            v3.VProgressLinear(indeterminate=True, absolute=True, location="bottom", color="primary", height=2,
                               active=("!!trame__busy",))
        with layout.drawer as d:
            d.width = 300
            d.border = "e"
            with html.Div(classes="px-4 pb-4"):
                head("Colour", "mdi-palette-outline")
                v3.VSelect(v_model=("color_by",), items=("options",), label="column", classes="mb-2")
                v3.VSelect(v_model=("cmap",), items=("cmaps",), label="colormap", classes="mb-1")
                with v3.VSlider(v_model=("opacity",), min=0.05, max=1, step=0.05, prepend_icon="mdi-circle-opacity"):
                    value("{{ opacity.toFixed(2) }}")
                with html.Div(v_if=("cats.length > 1",)):
                    head("Catalogs", "mdi-layers-triple-outline")
                    for i in range(len(cs)):
                        with html.Div(classes="d-flex align-center", style="gap: 4px"):
                            v3.VCheckbox(v_model=(f"cv{i}",), label=(f"cats[{i}].name",),
                                         title=(f"cats[{i}].n + ' events'",), style="flex: 0 0 130px; min-width: 0",
                                         color=(f"cats[{i}].color || 'primary'",))
                            v3.VSlider(v_model=("opacity" if i == 0 else f"co{i}",), min=0.05, max=1, step=0.05,
                                       disabled=(f"!cv{i}",), title="opacity",
                                       color=(f"cats[{i}].color || 'primary'",))
                head("Size", "mdi-resize")
                v3.VSelect(v_model=("size_mode",), items=("sizes",), label="by", classes="mb-1")
                with v3.VRangeSlider(v_model=("px",), min=1, max=60, step=1, prepend_icon="mdi-arrow-expand-horizontal",
                                     disabled=("size_mode != 'magnitude'",)):
                    value("{{ px[0] }}–{{ px[1] }} px")
                head("View", "mdi-axis-arrow")
                with html.Div(classes="d-flex mb-1", style="gap: 6px"):
                    for v, (icon, tip) in VIEWS.items():
                        v3.VBtn(icon=icon, size="small", rounded="lg", title=tip, click=(view, f"['{v}']"))
                head("Filters", "mdi-filter-variant")
                with v3.VRangeSlider(v_model=("mag_range",), min=("mag_lim[0]",), max=("mag_lim[1]",), step=0.1,
                                     prepend_icon="mdi-chart-bell-curve", v_if=("has_mag",), title="magnitude"):
                    value("M {{ mag_range[0].toFixed(1) }}–{{ mag_range[1].toFixed(1) }}")
                v3.VSelect(v_model=("cat_col",), items=("cat_cols",), label="category", v_if=("cat_cols.length",),
                           classes="mt-2 mb-1")
                with v3.VChipGroup(v_model=("cat_keep",), multiple=True, filter=True, column=True,
                                   selected_class="text-primary"):
                    v3.VChip("{{ v }}", v_for="v in cat_values", key="v", value=("v",), size="x-small", label=True)
                v3.VSwitch(v_model=("flagged_only",), label="flagged only", color="error")
                v3.VTextField(v_model=("search",), label="find id", prepend_inner_icon="mdi-magnify",
                              __events=[("keydown_enter", "keydown.enter")], keydown_enter=search,
                              append_inner_icon="mdi-arrow-right", click_appendInner=search)
                with html.Div(v_if=("layer_names.length",)):
                    head("Layers", "mdi-layers-outline")
                    for i, ln in enumerate(names):
                        with html.Div(classes="d-flex align-center", style="gap: 4px"):
                            v3.VCheckbox(v_model=(f"lv{i}",), label=ln, style="flex: 0 0 130px; min-width: 0",
                                         title=ln)
                            v3.VSlider(v_model=(f"lo{i}",), min=0.05, max=1, step=0.05, disabled=(f"!lv{i}",),
                                       title="opacity")
                head("Section", "mdi-box-cutter")
                v3.VSwitch(v_model=("sec_on",), label="vertical section", color="error")
                with html.Div(v_show=("sec_on",)):
                    with v3.VSlider(v_model=("sec_az",), min=0, max=180, step=1, prepend_icon="mdi-compass-outline",
                                    title="strike"):
                        value("{{ sec_az.toFixed(0) }}°")
                    with v3.VSlider(v_model=("sec_pos",), min=("-sec_lim",), max=("sec_lim",), step=("sec_step",),
                                    prepend_icon="mdi-arrow-split-vertical", title="offset"):
                        value("{{ sec_pos.toFixed(1) }}")
                    with v3.VSlider(v_model=("sec_width",), min=("sec_step",), max=("sec_wmax",), step=("sec_step",),
                                    prepend_icon="mdi-arrow-expand-horizontal", title="half width"):
                        value("±{{ sec_width.toFixed(1) }}")
                    with html.Div(classes="d-flex align-center mt-1", style="gap: 6px"):
                        v3.VBtn(icon="mdi-chevron-left", size="small", click=(step, "[-1]"),
                                title="previous slab ([, PageUp or Ctrl + wheel)")
                        v3.VBtn(icon="mdi-chevron-right", size="small", click=(step, "[1]"),
                                title="next slab (], PageDown or Ctrl + wheel)")
                        v3.VBtn("face on", size="small", prepend_icon="mdi-eye-outline", click=face)
                        html.Span("{{ unit }}", classes="text-caption text-medium-emphasis")
                    with html.Div(classes="d-flex align-center mt-1", style="gap: 4px"):
                        html.Span("width", classes="text-caption text-medium-emphasis")
                        for f in WIDTHS:
                            v3.VBtn(f"±{f * diag:.3g}", size="x-small", variant="outlined",
                                    click=f"sec_width = {round(f * diag, 3)}", title=f"{100 * f:g}% of the map")
                v3.VBtn("draw section", size="small", prepend_icon="mdi-vector-line", click=draw_line, classes="mt-1",
                        color=("sec_draw ? 'error' : undefined",), title="then click two points on the map (d)")
                head("Export", "mdi-export-variant")
                v3.VTextField(v_model=("shot",), label="screenshot", append_inner_icon="mdi-camera-outline",
                              click_appendInner=shot, classes="mb-2")
                v3.VTextField(v_model=("page",), label="static HTML", append_inner_icon="mdi-download",
                              click_appendInner=page)

        with layout.content, html.Div(classes="d-flex", style="height: calc(100vh - 48px)"):
            with html.Div(classes="d-flex flex-column", style="flex: 1 1 0; min-width: 0"):
                with html.Div(style="position: relative; flex: 1 1 0; min-height: 0"):
                    rv = vtkw.VtkRemoteView(
                        p.ren_win, interactive_ratio=2,
                        interactor_events=("events", ["MouseMove", "LeftButtonPress", "LeftButtonRelease",
                                                      "KeyPress"]),
                        MouseMove=(move, "[$event.position]"), LeftButtonPress=(press, "[$event.position]"),
                        LeftButtonRelease=(release, "[$event.position]"), KeyPress=(key, "[$event.key]"))
                    ctrl.view_update = rv.update
                    with html.Div(v_show=("sec_on",), style=f"position:absolute; left:10px; bottom:10px; width:{mw}px; "
                                  f"padding:4px; {CARD}"):
                        with html.Div(style=f"position:relative; height:{mh}px"):
                            html.Div(v_html=("map_bg",), style="position:absolute; inset:0")
                            html.Div(v_html=("map_sec",), style="position:absolute; inset:0")
                        html.Div("{{ sec_label }}", style="font-size:10px; opacity:.8")
                    html.Pre("{{ hover }}", v_show=("hover",),
                             style=f"position:absolute; top:10px; right:10px; margin:0; padding:6px 10px; "
                                   f"font-size:12px; line-height:1.35; {CARD}")
                with v3.VSheet(v_if=("has_time",), classes="px-4 pt-2 pb-2", border="t"):
                    html.Div(v_html=("hist",))
                    v3.VRangeSlider(v_model=("t_range",), min=("t_lim[0]",), max=("t_lim[1]",), step=1,
                                    v_if=("t_mode == 'range'",))
                    v3.VSlider(v_model=("t_end",), min=("t_lim[0]",), max=("t_lim[1]",), step=1,
                               v_if=("t_mode == 'sliding' || t_mode == 'cumulative'",))
                    with html.Div(classes="d-flex flex-wrap align-center mt-1", style="gap: 8px"):
                        with v3.VBtnToggle(v_model=("t_mode",), density="compact", variant="outlined", divided=True,
                                           mandatory=True, color="primary"):
                            for m in MODES:
                                v3.VBtn(m, value=m, size="small")
                        v3.VBtn(icon=("playing ? 'mdi-pause' : 'mdi-play'",), size="small", click=play,
                                color="primary", title="play")
                        v3.VCheckbox(v_model=("t_fade",), label="fade", style="flex: 0 0 auto",
                                     disabled=("t_mode != 'sliding' && t_mode != 'cumulative'",))
                        v3.VTextField(v_model_number=("t_len",), type="number", label=("`window (${t_unit})`",),
                                      style="max-width: 110px", disabled=("t_mode != 'sliding'",))
                        v3.VTextField(v_model_number=("t_step",), type="number", label=("`step (${t_unit})`",),
                                      style="max-width: 95px")
                        v3.VTextField(v_model=("movie",), label="movie", append_inner_icon="mdi-movie-open-outline",
                                      click_appendInner=movie, style="max-width: 180px")
                        v3.VSpacer()
                        html.Div("{{ t_label }}", classes="text-caption text-medium-emphasis")
            with v3.VSheet(v_show=("panel",), classes="pa-4 overflow-y-auto", border="s",
                           style="flex: 0 0 320px"):
                html.Div("{{ event_title || 'Event' }}", classes="text-subtitle-2 mb-1")
                html.Div("Click an event to see its fields; space flags the event under the cursor.",
                         v_show=("!event.length",), classes="text-caption text-medium-emphasis")
                with html.Table(style="font-size:12px; width:100%; border-collapse:collapse", v_show=("event.length",)):
                    with html.Tr(v_for="(row, i) in event", key="i"):
                        html.Td("{{ row[0] }}", classes="text-medium-emphasis",
                                style="padding:2px 10px 2px 0; white-space:nowrap; vertical-align:top")
                        html.Td("{{ row[1] }}", style="padding:2px 0; word-break:break-all")
                v3.VBtn("{{ flagged ? 'Unflag' : 'Flag for review' }}", v_show=("event.length",),
                        prepend_icon=("flagged ? 'mdi-flag-off-outline' : 'mdi-flag-outline'",),
                        color="error", variant=("flagged ? 'outlined' : 'flat'",), size="small", classes="my-3",
                        click=(toggle, "[]"))
                v3.VDivider(classes="my-3")
                with html.Div(classes="d-flex align-center mb-1"):
                    html.Div("Flags", classes="text-subtitle-2")
                    v3.VChip("{{ flags.length }}", size="x-small", color="error", classes="ml-2")
                html.Div("No flags yet.", v_show=("!flags.length",), classes="text-caption text-medium-emphasis")
                v3.VDataTable(headers=("flag_headers",), items=("flags",), density="compact", items_per_page=10,
                              v_show=("flags.length",), style="font-size:11px", classes="bg-transparent")
                v3.VTextField(v_model=("path",), label="flags file", classes="mt-3")
                with html.Div(classes="d-flex mt-2", style="gap: 8px"):
                    v3.VBtn("Export CSV", size="small", prepend_icon="mdi-download", click=export,
                            disabled=("!flags.length",))
                    v3.VBtn("Clear", size="small", variant="text", click=clear, disabled=("!flags.length",))
            v3.VSnackbar("{{ message }}", v_model=("show_message",), timeout=4000)
    s.update({"map_bg": background(), "map_sec": "", "sec_label": ""})
    categories(s.cat_col)
    if s.dark:
        set_look(p, True)
    apply(False)
    ctrl.on_server_ready.add(lambda **_: ctrl.view_update())
    ctrl.draw, ctrl.select, ctrl.toggle, ctrl.apply, ctrl.search = draw, event, toggle, apply, search
    ctrl.face, ctrl.cut, ctrl.layer, ctrl.step, ctrl.move, ctrl.look = face, section, layer, step, move, look
    ctrl.draw_line, ctrl.corner, ctrl.widen, ctrl.key = draw_line, corner, widen, key
    ctrl.press, ctrl.release, ctrl.catalogs = press, release, catalogs
    if len(cs) > 1 and s.has_mag:
        draw()
    return server


def main(argv=None):
    """Command line: ``pituplots-3d <catalog> [--config yaml] [--port 8080]``."""
    a = argparse.ArgumentParser(prog="pituplots-3d", description="Explore a catalog in 3D in the browser.")
    a.add_argument("catalog")
    a.add_argument("--config")
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--host", default="localhost", help="0.0.0.0 to share on the local network")
    a.add_argument("--no-browser", action="store_true")
    a.add_argument("--title")
    o = a.parse_args(argv)
    cat = read_catalog(o.catalog, config=o.config)
    server = build_app(cat, config=o.config, title=o.title or f"{Path(o.catalog).name} · {len(cat)} events",
                       label=Path(o.catalog).name.split(".")[0])
    server.start(port=o.port, host=o.host, open_browser=not o.no_browser)
