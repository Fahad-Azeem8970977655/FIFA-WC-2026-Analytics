"""Plotly visualisations: pitch, passing sequences, shot maps, goal mouth, heat maps, networks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

L, W = 105.0, 68.0
TEAM_A = "#06b6d4"  # cyan
TEAM_B = "#f97316"  # orange
GOLD = "#f59e0b"
GREEN = "#10b981"
RED = "#ef4444"
PURPLE = "#8b5cf6"
BLUE = "#3b82f6"
PINK = "#ec4899"
SLATE = "#64748b"
BG = "rgba(0,0,0,0)"
GRASS_A = "#0f3b2a"
GRASS_B = "#11452f"
LINE = "rgba(255,255,255,0.55)"


# --------------------------------------------------------------------------- #
# Theme (light / dark) – set once per run from core.ui
# --------------------------------------------------------------------------- #
THEMES = {
    "dark": dict(mode="dark", text="#e6edf7", muted="#9fb3c8", grid="rgba(255,255,255,0.08)", ref="rgba(255,255,255,0.40)", off_pitch="rgba(255,255,255,0.60)",
                 panel="#111a2e", panel2="#15213a", border="rgba(255,255,255,0.12)"),
    "light": dict(mode="light", text="#0f172a", muted="#475569", grid="rgba(15,23,42,0.10)", ref="rgba(15,23,42,0.45)", off_pitch="rgba(15,23,42,0.65)",
                  panel="#ffffff", panel2="#eef3fb", border="rgba(15,23,42,0.18)"),
}
THEME: dict = dict(THEMES["dark"])


def set_theme(mode: str) -> None:
    """Switch chart colours (text, grid, reference lines) in place; brand colours work on both backgrounds."""
    THEME.clear()
    THEME.update(THEMES["light" if mode == "light" else "dark"])


def gold_text() -> str:
    """Amber that stays readable as TEXT on the active background (brighter on dark, deeper on light)."""
    return "#fbbf24" if THEME["mode"] == "dark" else "#b45309"


def ref() -> str:
    """Colour for reference / zero lines on non-pitch charts."""
    return THEME["ref"]

SEQ_COLORS = [
    "#22d3ee", "#f97316", "#a78bfa", "#facc15", "#34d399", "#f472b6", "#60a5fa", "#fb7185",
    "#a3e635", "#2dd4bf", "#fbbf24", "#c084fc", "#38bdf8", "#f59e0b", "#4ade80", "#e879f9",
]
PASS_COLOR_MODES = ["By sequence", "By outcome", "By direction", "By pass length", "By pass type", "By xT added", "By player", "By match phase"]


def rgba(color: str, alpha) -> str:
    """'#rrggbb' + alpha (0-1 float or 2-digit hex string) -> 'rgba(r,g,b,a)' (accepted by every Plotly version)."""
    if not isinstance(color, str) or not color.startswith("#") or len(color) < 7:
        return color
    if isinstance(alpha, str):
        alpha = int(alpha, 16) / 255
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


# --------------------------------------------------------------------------- #
# Coordinates
# --------------------------------------------------------------------------- #
def tx(x, flip=False):
    x = np.asarray(x, dtype=float)
    return (100 - x) * L / 100 if flip else x * L / 100


def ty(y, flip=False):
    y = np.asarray(y, dtype=float)
    return (100 - y) * W / 100 if flip else y * W / 100


def short_name(n: str | None) -> str:
    if not isinstance(n, str) or not n:
        return "?"
    parts = n.split()
    return parts[-1] if len(parts) > 1 else n


# --------------------------------------------------------------------------- #
# Pitch
# --------------------------------------------------------------------------- #
def _arc(cx, cy, r, a0, a1, n=40):
    a = np.radians(np.linspace(a0, a1, n))
    return cx + r * np.cos(a), cy + r * np.sin(a)


def _path(xs, ys):
    return "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


def pitch(height: int = 540, half: bool = False, title: str | None = None, margin: int = 6) -> go.Figure:
    fig = go.Figure()
    shapes = []
    n = 14
    sw = L / n
    for i in range(n):
        shapes.append(dict(type="rect", x0=i * sw, x1=(i + 1) * sw, y0=0, y1=W,
                           fillcolor=GRASS_A if i % 2 == 0 else GRASS_B, line=dict(width=0), layer="below"))
    ln = dict(color=LINE, width=1.4)

    def rect(x0, y0, x1, y1):
        shapes.append(dict(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=ln, fillcolor="rgba(0,0,0,0)", layer="below"))

    def line(x0, y0, x1, y1):
        shapes.append(dict(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=ln, layer="below"))

    rect(0, 0, L, W)
    line(L / 2, 0, L / 2, W)
    cx, cy = _arc(L / 2, W / 2, 9.15, 0, 360, 80)
    shapes.append(dict(type="path", path=_path(cx, cy), line=ln, layer="below"))
    shapes.append(dict(type="circle", x0=L / 2 - 0.4, x1=L / 2 + 0.4, y0=W / 2 - 0.4, y1=W / 2 + 0.4,
                       fillcolor=LINE, line=dict(width=0), layer="below"))
    for side in (0, 1):
        s = 1 if side == 0 else -1
        x_goal = 0 if side == 0 else L
        rect(x_goal, W / 2 - 20.16, x_goal + s * 16.5, W / 2 + 20.16)
        rect(x_goal, W / 2 - 9.16, x_goal + s * 5.5, W / 2 + 9.16)
        rect(x_goal, W / 2 - 3.66, x_goal - s * 2.0, W / 2 + 3.66)  # goal frame
        px = x_goal + s * 11
        shapes.append(dict(type="circle", x0=px - 0.35, x1=px + 0.35, y0=W / 2 - 0.35, y1=W / 2 + 0.35,
                           fillcolor=LINE, line=dict(width=0), layer="below"))
        ang = np.degrees(np.arccos(5.5 / 9.15))
        a0, a1 = (-ang, ang) if side == 0 else (180 - ang, 180 + ang)
        ax, ay = _arc(px, W / 2, 9.15, a0, a1)
        shapes.append(dict(type="path", path=_path(ax, ay), line=ln, layer="below"))
    for (x, y, a0, a1) in [(0, 0, 0, 90), (0, W, -90, 0), (L, 0, 90, 180), (L, W, 180, 270)]:
        ax, ay = _arc(x, y, 1.0, a0, a1, 12)
        shapes.append(dict(type="path", path=_path(ax, ay), line=ln, layer="below"))

    fig.update_layout(
        shapes=shapes, height=height, paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=margin, r=margin, t=40 if title else margin, b=margin),
        xaxis=dict(range=[(L / 2 - 2) if half else -4, L + 4], visible=False, fixedrange=True),
        yaxis=dict(range=[-3, W + 3], visible=False, scaleanchor="x", scaleratio=1, fixedrange=True),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0b1220", font_size=12),
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        font=dict(color=THEME["text"]),
        dragmode=False,
    )
    return fig


def label_teams(fig, home: str, away: str, home_color=TEAM_A, away_color=TEAM_B):
    """Team names above each half (home attacks right, away attacks left)."""
    fig.add_annotation(x=L * 0.75, y=W + 1.9, text=f"<b>{home}</b> ▶", showarrow=False, font=dict(size=13, color=home_color))
    fig.add_annotation(x=L * 0.25, y=W + 1.9, text=f"◀ <b>{away}</b>", showarrow=False, font=dict(size=13, color=away_color))


def attack_arrow(fig, label="Attacking direction", y=-1.8, flip=False):
    x0, x1 = (L * 0.62, L * 0.38) if flip else (L * 0.38, L * 0.62)
    fig.add_annotation(x=x1, y=y, ax=x0, ay=y, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowcolor=THEME["off_pitch"], arrowwidth=1.5,
                       text="", opacity=0.9)
    fig.add_annotation(x=L / 2, y=y - 1.6, text=label, showarrow=False, font=dict(size=10, color=THEME["off_pitch"]))


# --------------------------------------------------------------------------- #
# Passing layers
# --------------------------------------------------------------------------- #
def _arrow_group(fig, x0, y0, x1, y1, color, name, hover, width=2.2, opacity=0.9, legendgroup=None,
                 showlegend=True, arrows=True, dash=None):
    xs, ys = [], []
    for a, b, c, d in zip(x0, y0, x1, y1):
        xs += [a, c, None]
        ys += [b, d, None]
    lg = legendgroup or name
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash),
                             opacity=opacity, name=name, legendgroup=lg, showlegend=showlegend, hoverinfo="skip"))
    if arrows:
        ang = np.degrees(np.arctan2(np.asarray(x1) - np.asarray(x0), np.asarray(y1) - np.asarray(y0)))
        fig.add_trace(go.Scatter(
            x=x1, y=y1, mode="markers", showlegend=False, legendgroup=lg, hoverinfo="skip",
            marker=dict(symbol="arrow", size=9 + width * 0.8, angle=ang, angleref="up", color=color,
                        opacity=min(1, opacity + 0.05), line=dict(width=0)),
        ))
    mx = (np.asarray(x0) + np.asarray(x1)) / 2
    my = (np.asarray(y0) + np.asarray(y1)) / 2
    fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", showlegend=False, legendgroup=lg,
                             marker=dict(size=12, color=color, opacity=0.0), text=hover,
                             hovertemplate="%{text}<extra></extra>"))


def _pass_hover(df: pd.DataFrame) -> list[str]:
    out = []
    for r in df.itertuples():
        rec = f" → <b>{r.recipient}</b>" if isinstance(getattr(r, "recipient", None), str) else ""
        flags = []
        if getattr(r, "is_assist", False):
            flags.append("⭐ Assist")
        if getattr(r, "is_key_pass", False):
            flags.append("🔑 Key pass")
        if getattr(r, "progressive", False):
            flags.append("↗ Progressive")
        fl = ("<br>" + " · ".join(flags)) if flags else ""
        xt = f" · xT {r.xt:+.3f}" if hasattr(r, "xt") and pd.notna(r.xt) else ""
        out.append(f"<b>{r.player_name}</b>{rec}<br>{int(r.minute)}' · {r.pass_len:.0f} m · {r.pass_dir}<br>"
                   f"{'Completed' if r.ok else 'Failed'}{xt}{fl}")
    return out


def _group_passes(df: pd.DataFrame, mode: str, offset: int = 0):
    """Return list of (label, colour, sub_df)."""
    groups = []
    if mode == "By sequence":
        for i, (sid, sub) in enumerate(df.groupby("seq_id", sort=True)):
            groups.append((f"Seq {i + 1}", SEQ_COLORS[(i + offset) % len(SEQ_COLORS)], sub))
    elif mode == "By outcome":
        groups = [("Completed", GREEN, df[df.ok]), ("Failed", RED, df[~df.ok])]
    elif mode == "By direction":
        groups = [("Forward", TEAM_A, df[df.pass_dir == "Forward"]), ("Sideways", GOLD, df[df.pass_dir == "Sideways"]),
                  ("Backward", PINK, df[df.pass_dir == "Backward"])]
    elif mode == "By pass length":
        groups = [("Short (<15 m)", BLUE, df[df.pass_len < 15]),
                  ("Medium (15–30 m)", GOLD, df[(df.pass_len >= 15) & (df.pass_len < 30)]),
                  ("Long (≥30 m)", TEAM_B, df[df.pass_len >= 30])]
    elif mode == "By pass type":
        assist = df[df.is_assist]
        key = df[df.is_key_pass & ~df.is_assist]
        used = assist.index.union(key.index)
        prog = df[df.progressive & ~df.index.isin(used)]
        used = used.union(prog.index)
        fail = df[~df.ok & ~df.index.isin(used)]
        used = used.union(fail.index)
        other = df[~df.index.isin(used)]
        groups = [("Assist", GOLD, assist), ("Key pass", TEAM_B, key), ("Progressive", TEAM_A, prog),
                  ("Other completed", SLATE, other), ("Failed", RED, fail)]
    elif mode == "By xT added" and "xt" in df:
        x = df.xt
        groups = [("Failed", RED, df[~df.ok]), ("Backwards / negative xT", "#64748b", df[df.ok & (x < 0)]),
                  ("Low (0–0.01)", BLUE, df[df.ok & (x >= 0) & (x < 0.01)]),
                  ("Medium (0.01–0.03)", TEAM_A, df[df.ok & (x >= 0.01) & (x < 0.03)]),
                  ("High (0.03–0.08)", GOLD, df[df.ok & (x >= 0.03) & (x < 0.08)]),
                  ("Elite (≥0.08)", TEAM_B, df[df.ok & (x >= 0.08)])]
    elif mode == "By player":
        order = df.player_name.value_counts().index
        for i, p in enumerate(order):
            groups.append((p, SEQ_COLORS[(i + offset) % len(SEQ_COLORS)], df[df.player_name == p]))
    elif mode == "By match phase":
        bands = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 75), (75, 90), (90, 140)]
        cols = ["#818cf8", "#60a5fa", "#22d3ee", "#34d399", "#facc15", "#f97316", "#f87171"]
        for (a, b), c in zip(bands, cols):
            sub = df[(df.minute >= a) & (df.minute < b)]
            groups.append((f"{a}–{b if b < 140 else '120+'}'", c, sub))
    return [g for g in groups if len(g[2])]


def add_pass_layer(fig, df: pd.DataFrame, mode: str = "By outcome", flip: bool = False, width: float = 2.0,
                   opacity: float = 0.85, arrows: bool = True, max_passes: int = 900, label_prefix: str = "",
                   offset: int = 0):
    df = df[(df.event_type == "pass") & df.end_x.notna()].copy()
    if df.empty:
        return fig
    if len(df) > max_passes:
        df = df.sample(max_passes, random_state=1).sort_index()
    for label, color, sub in _group_passes(df, mode, offset):
        _arrow_group(
            fig, tx(sub.x, flip), ty(sub.y, flip), tx(sub.end_x, flip), ty(sub.end_y, flip),
            color, f"{label_prefix}{label} ({len(sub)})", _pass_hover(sub), width=width, opacity=opacity, arrows=arrows,
            showlegend=not (mode in ("By sequence", "By player") and len(df) > 400),
        )
    return fig


def add_start_dots(fig, df, flip=False, color="#fff", size=6, name=None):
    fig.add_trace(go.Scatter(x=tx(df.x, flip), y=ty(df.y, flip), mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=size, color=color, opacity=0.8, line=dict(width=0))))


def sequence_detail(seq_ev: pd.DataFrame, flip: bool = False, upto: int | None = None, height: int = 560,
                    title: str | None = None, goal: bool = False, shot_row: pd.Series | None = None,
                    ghost: bool = True) -> go.Figure:
    """Step-by-step view of one possession sequence. Passes are numbered and coloured from cool (start) to warm (end)."""
    fig = pitch(height=height, title=title)
    ev = seq_ev.copy()
    acts = ev[ev.event_type.isin(["pass", "shot", "dribble"])]
    passes = ev[(ev.event_type == "pass") & ev.end_x.notna()]
    n = len(passes)
    if upto is not None:
        keep_ids = set(passes.index[:upto])
    else:
        keep_ids = set(passes.index)
    cmap = _gradient(max(n, 2))
    for i, (idx, r) in enumerate(passes.iterrows()):
        shown = idx in keep_ids
        if not shown and not ghost:
            continue
        col = cmap[i]
        op = 0.95 if shown else 0.12
        hov = _pass_hover(passes.loc[[idx]])
        _arrow_group(fig, [tx(r.x, flip)], [ty(r.y, flip)], [tx(r.end_x, flip)], [ty(r.end_y, flip)], col,
                     f"{i + 1}. {short_name(r.player_name)}", hov, width=3.2 if shown else 1.2, opacity=op,
                     showlegend=shown, legendgroup=f"p{i}")
        if shown:
            fig.add_trace(go.Scatter(x=[tx(r.x, flip)], y=[ty(r.y, flip)], mode="markers+text", text=[str(i + 1)],
                                     textfont=dict(size=10, color="#0b1220"), showlegend=False, hoverinfo="skip",
                                     marker=dict(size=17, color=col, line=dict(color="#fff", width=1.2))))
    # shot
    shots = ev[ev.event_type == "shot"]
    show_shot = upto is None or upto >= n
    if show_shot:
        for _, s in shots.iterrows():
            sx, sy = tx(s.x, flip), ty(s.y, flip)
            gcy = s.get("gcy", np.nan)
            is_goal = bool(s.get("is_goal", False))
            col = GOLD if is_goal else "#ffffff"
            gx = tx(100, flip)
            gy = (gcy if pd.notna(gcy) else 34.0)
            gy = (W - gy) if flip else gy
            fig.add_trace(go.Scatter(x=[sx, gx], y=[sy, gy], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=col, width=3.2, dash="solid" if is_goal else "dot")))
            fig.add_trace(go.Scatter(
                x=[sx], y=[sy], mode="markers", name="Goal" if is_goal else "Shot", showlegend=True,
                marker=dict(symbol="star" if is_goal else "circle", size=24 if is_goal else 16, color=col,
                            line=dict(color="#0b1220", width=1.5)),
                hovertemplate=(f"<b>{s.player_name}</b><br>{int(s.minute)}' · xG {s.get('xg', np.nan):.2f}"
                               f"<br>{s.get('shot_type')} · {s.get('situation')}<extra></extra>")))
            fig.add_trace(go.Scatter(x=[gx], y=[gy], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="x", size=10, color=col, line=dict(width=2, color=col))))
    attack_arrow(fig, flip=flip)
    return fig


def _gradient(n: int) -> list[str]:
    # cool -> warm
    stops = [(34, 211, 238), (167, 139, 250), (244, 114, 182), (251, 191, 36), (249, 115, 22)]
    out = []
    for i in range(n):
        p = i / max(n - 1, 1) * (len(stops) - 1)
        k = min(int(p), len(stops) - 2)
        f = p - k
        c = tuple(int(stops[k][j] + (stops[k + 1][j] - stops[k][j]) * f) for j in range(3))
        out.append("#%02x%02x%02x" % c)
    return out


# --------------------------------------------------------------------------- #
# Shots
# --------------------------------------------------------------------------- #
RESULT_STYLE = {
    "Goal": dict(symbol="star", color=GOLD, line="#0b1220"),
    "Own goal": dict(symbol="star-diamond", color=PINK, line="#0b1220"),
    "Saved": dict(symbol="circle", color=BLUE, line="#0b1220"),
    "Hit post": dict(symbol="diamond", color=PURPLE, line="#0b1220"),
    "Off target": dict(symbol="x", color=SLATE, line="#0b1220"),
    "Blocked": dict(symbol="square", color="#64748b", line="#0b1220"),
}


def add_shot_layer(fig, shots: pd.DataFrame, flip: bool = False, lines: bool = True, team_color: str | None = None,
                   name_prefix: str = "", show_off: bool = True):
    if shots.empty:
        return fig
    for res, style in RESULT_STYLE.items():
        sub = shots[shots.result == res]
        if sub.empty:
            continue
        if res in ("Off target", "Blocked") and not show_off:
            continue
        # origin -> goal mouth lines
        if lines:
            tgt = sub[sub.goalCrossedY.notna() & sub.result.isin(["Goal", "Saved", "Hit post", "Own goal"])]
            if len(tgt) and res != "Own goal":
                gx = np.full(len(tgt), tx(100, flip))
                gy = tgt.goalCrossedY.to_numpy()
                gy = (W - gy) if flip else gy
                xs, ys = [], []
                for a, b, c, d in zip(tx(tgt.x_opta, flip), ty(tgt.y_opta, flip), gx, gy):
                    xs += [a, c, None]
                    ys += [b, d, None]
                col = GOLD if res == "Goal" else "rgba(148,163,184,0.45)"
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", showlegend=False, hoverinfo="skip",
                                         line=dict(color=col, width=2.2 if res == "Goal" else 1, dash="solid" if res == "Goal" else "dot"),
                                         opacity=0.9 if res == "Goal" else 0.6))
        size = 9 + sub.xg.fillna(0.05).clip(0, 1) * 38
        if res in ("Goal", "Own goal"):
            size = size + 6
        hover = [
            f"<b>{r.player_name}</b> ({r.team})<br>{int(r.minute)}'{'+' + str(int(r.minute_added)) if pd.notna(r.minute_added) and r.minute_added > 0 else ''}"
            f" · <b>{res}</b><br>xG {r.xg:.2f}" + (f" · xGOT {r.xgot:.2f}" if pd.notna(r.xgot) else "")
            + f"<br>{r.shotType} · {r.situation}<br>{r.zone} · {r.distance_m:.0f} m"
            for r in sub.itertuples()
        ]
        mcolor = style["color"] if team_color is None or res not in ("Saved", "Blocked", "Off target") else team_color
        fig.add_trace(go.Scatter(
            x=tx(sub.x_opta, flip), y=ty(sub.y_opta, flip), mode="markers",
            name=f"{name_prefix}{res} ({len(sub)})",
            marker=dict(symbol=style["symbol"], size=size, color=mcolor, opacity=0.95 if res in ("Goal", "Own goal") else 0.75,
                        line=dict(color=style["line"], width=1.3 if res in ("Goal", "Own goal") else 0.7)),
            text=hover, hovertemplate="%{text}<extra></extra>"))
    return fig


def add_heat(fig, x, y, flip=False, colorscale=None, sigma=1.4, bins=(36, 24), opacity=0.85):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return fig
    xm, ym = tx(x[m], flip), ty(y[m], flip)
    H, xe, ye = np.histogram2d(xm, ym, bins=bins, range=[[0, L], [0, W]])
    H = gaussian_filter(H, sigma=sigma)
    H = H / H.max() if H.max() > 0 else H
    cs = colorscale or [[0, "rgba(34,211,238,0)"], [0.15, "rgba(34,211,238,0.12)"], [0.45, "rgba(250,204,21,0.45)"],
                        [0.75, "rgba(249,115,22,0.75)"], [1, "rgba(239,68,68,0.95)"]]
    fig.add_trace(go.Heatmap(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=H.T, colorscale=cs, showscale=False,
                             hoverinfo="skip", zsmooth="best", opacity=opacity))
    return fig


# --------------------------------------------------------------------------- #
# Goal mouth (front view, shooter's perspective)
# --------------------------------------------------------------------------- #
def goalmouth(shots: pd.DataFrame, title: str | None = None, height: int = 330, show_zones: bool = True,
              color_by: str = "result") -> go.Figure:
    fig = go.Figure()
    gw, gh = 7.32, 2.44
    shapes = []
    for i in range(-6, 7):  # net
        shapes.append(dict(type="line", x0=i * 0.61, x1=i * 0.61, y0=0, y1=gh, line=dict(color="rgba(255,255,255,0.07)", width=1)))
    for j in range(0, 5):
        shapes.append(dict(type="line", x0=-gw / 2, x1=gw / 2, y0=j * 0.61, y1=j * 0.61, line=dict(color="rgba(255,255,255,0.07)", width=1)))
    if show_zones:
        for k in (-gw / 6, gw / 6):
            shapes.append(dict(type="line", x0=k, x1=k, y0=0, y1=gh, line=dict(color="rgba(255,255,255,0.28)", width=1, dash="dash")))
        for k in (gh / 3, 2 * gh / 3):
            shapes.append(dict(type="line", x0=-gw / 2, x1=gw / 2, y0=k, y1=k, line=dict(color="rgba(255,255,255,0.28)", width=1, dash="dash")))
    shapes += [
        dict(type="line", x0=-gw / 2, x1=-gw / 2, y0=0, y1=gh, line=dict(color="#fff", width=5)),
        dict(type="line", x0=gw / 2, x1=gw / 2, y0=0, y1=gh, line=dict(color="#fff", width=5)),
        dict(type="line", x0=-gw / 2, x1=gw / 2, y0=gh, y1=gh, line=dict(color="#fff", width=5)),
        dict(type="line", x0=-5.2, x1=5.2, y0=0, y1=0, line=dict(color="rgba(255,255,255,0.5)", width=2)),
    ]
    d = shots[shots.goalCrossedY.notna() & shots.goalCrossedZ.notna()]
    d = d[d.result.isin(["Goal", "Saved", "Hit post", "Off target"])]
    for res in ["Saved", "Off target", "Hit post", "Goal"]:
        sub = d[d.result == res]
        if sub.empty:
            continue
        st_ = RESULT_STYLE[res]
        hov = [f"<b>{r.player_name}</b> ({r.team})<br>{int(r.minute)}' · {res}<br>xG {r.xg:.2f} · xGOT {0 if pd.isna(r.xgot) else r.xgot:.2f}<br>{r.zone}"
               for r in sub.itertuples()]
        fig.add_trace(go.Scatter(
            x=34.0 - sub.goalCrossedY, y=sub.goalCrossedZ, mode="markers", name=f"{res} ({len(sub)})", text=hov,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(symbol=st_["symbol"], size=15 if res == "Goal" else 9, color=st_["color"],
                        opacity=0.95 if res == "Goal" else 0.55, line=dict(color="#0b1220", width=1))))
    fig.update_layout(
        shapes=shapes, height=height, paper_bgcolor=BG, plot_bgcolor=GRASS_A,
        margin=dict(l=6, r=6, t=34 if title else 6, b=6),
        xaxis=dict(range=[-5.4, 5.4], visible=False, fixedrange=True),
        yaxis=dict(range=[-0.35, 3.1], visible=False, scaleanchor="x", scaleratio=1, fixedrange=True),
        legend=dict(orientation="h", y=-0.02, x=0, font=dict(size=11)),
        title=dict(text=title, x=0.01, font=dict(size=14)) if title else None,
        font=dict(color=THEME["text"]), dragmode=False,
    )
    return fig


def goalmouth_zone_grid(shots: pd.DataFrame, title: str = "Goals by goal-mouth zone", height: int = 300) -> go.Figure:
    """3x3 heat grid of goals (shooter's view) with conversion per zone."""
    labels = [["High left", "High centre", "High right"], ["Mid left", "Centre", "Mid right"], ["Low left", "Low centre", "Low right"]]
    on = shots[shots.gm_zone.notna() & shots.result.isin(["Goal", "Saved", "Hit post"])]
    goals = on[on.result == "Goal"].gm_zone.value_counts()
    tot = on.gm_zone.value_counts()
    z = [[int(goals.get(lb, 0)) for lb in row] for row in labels]
    txt = [[f"<b>{goals.get(lb, 0)}</b><br><span style='font-size:11px'>{(goals.get(lb, 0) / tot.get(lb, 1) * 100 if tot.get(lb, 0) else 0):.0f}% of on-target</span>" for lb in row] for row in labels]
    fig = go.Figure(go.Heatmap(z=z, text=txt, texttemplate="%{text}", x=["Left", "Centre", "Right"], y=["High", "Mid", "Low"],
                               colorscale=[[0, "#dbeafe"], [0.5, "#7dd3fc"], [1, "#fbbf24"]], showscale=False, textfont=dict(color="#0f172a", size=13),
                               hovertemplate="%{y} %{x}<br>%{z} goals<extra></extra>", xgap=3, ygap=3))
    fig.update_layout(height=height, margin=dict(l=6, r=6, t=34, b=6), paper_bgcolor=BG, plot_bgcolor=BG,
                      title=dict(text=title, x=0.01, font=dict(size=14)),
                      yaxis=dict(autorange="reversed", fixedrange=True), xaxis=dict(fixedrange=True),
                      font=dict(color=THEME["text"]), dragmode=False)
    return fig


# --------------------------------------------------------------------------- #
# Pass network
# --------------------------------------------------------------------------- #
def pass_network(ev_team: pd.DataFrame, min_passes: int = 3, height: int = 540, color: str = TEAM_A,
                 title: str | None = None, starters_only: bool = True) -> go.Figure:
    fig = pitch(height=height, title=title)
    p = ev_team[(ev_team.event_type == "pass") & ev_team.ok & ev_team.player_name.notna()]
    if p.empty:
        return fig
    # node positions = average of pass origins and reception points
    recv = p[p.recipient.notna()]
    pos_o = p.groupby("player_name")[["x", "y"]].mean()
    pos_r = recv.groupby("recipient")[["end_x", "end_y"]].mean().rename(columns={"end_x": "x", "end_y": "y"})
    pos = pd.concat([pos_o.assign(w=p.groupby("player_name").size()), pos_r.assign(w=recv.groupby("recipient").size())])
    pos = pos.groupby(level=0).apply(lambda d: pd.Series({"x": np.average(d.x, weights=d.w), "y": np.average(d.y, weights=d.w), "w": d.w.sum()}))
    cnt = p[p.recipient.notna()].groupby(["player_name", "recipient"]).size().reset_index(name="n")
    cnt["pair"] = cnt.apply(lambda r: tuple(sorted([r.player_name, r.recipient])), axis=1)
    pair = cnt.groupby("pair").n.sum().reset_index()
    pair = pair[pair.n >= min_passes]
    nmax = pair.n.max() if len(pair) else 1
    nodes = set()
    for r in pair.itertuples():
        a, b = r.pair
        if a not in pos.index or b not in pos.index:
            continue
        nodes |= {a, b}
        w = 1 + 9 * r.n / nmax
        fig.add_trace(go.Scatter(x=[tx(pos.loc[a, "x"]), tx(pos.loc[b, "x"])], y=[ty(pos.loc[a, "y"]), ty(pos.loc[b, "y"])],
                                 mode="lines", line=dict(color=color, width=w), opacity=0.25 + 0.6 * r.n / nmax,
                                 hovertemplate=f"{a} ↔ {b}<br>{r.n} completed passes<extra></extra>", showlegend=False))
    nd = pos.loc[[n for n in pos.index if n in nodes]] if nodes else pos
    wmax = nd.w.max() if len(nd) else 1
    fig.add_trace(go.Scatter(
        x=tx(nd.x), y=ty(nd.y), mode="markers+text", text=[short_name(n) for n in nd.index], textposition="top center",
        textfont=dict(size=11, color="#fff"), showlegend=False,
        marker=dict(size=14 + 22 * nd.w / wmax, color=color, line=dict(color="#fff", width=1.5), opacity=0.95),
        hovertext=[f"<b>{n}</b><br>{int(w)} involvements" for n, w in zip(nd.index, nd.w)], hoverinfo="text"))
    attack_arrow(fig)
    return fig


# --------------------------------------------------------------------------- #
# Generic charts
# --------------------------------------------------------------------------- #
def style(fig, height=320, title=None, legend=True):
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=THEME["text"]),
                      margin=dict(l=8, r=8, t=38 if title else 10, b=8),
                      title=dict(text=title, x=0.01, font=dict(size=14)) if title else None,
                      showlegend=legend, legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)),
                      hoverlabel=dict(bgcolor="#0b1220"))
    fig.update_xaxes(gridcolor=THEME["grid"], zeroline=False, linecolor=THEME["border"])
    fig.update_yaxes(gridcolor=THEME["grid"], zeroline=False, linecolor=THEME["border"])
    return fig


def xg_race(shots: pd.DataFrame, home: str, away: str, home_color=TEAM_A, away_color=TEAM_B, height=330) -> go.Figure:
    fig = go.Figure()
    s = shots[~shots.is_shootout].sort_values("minute_total")
    end = max(95, int(s.minute_total.max()) + 2 if len(s) else 95)
    for team, col in ((home, home_color), (away, away_color)):
        t = s[s.team == team]
        xs = [0] + t.minute_total.tolist() + [end]
        ys = [0] + t.xg.fillna(0).cumsum().tolist()
        ys = ys + [ys[-1]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=3, shape="hv"), name=f"{team} xG {ys[-1]:.2f}",
                                 fill="tozeroy", fillcolor=rgba(col, "1a")))
        g = s[(s.scorer_team == team) & s.is_goal]
        if len(g):
            cum = [t[t.minute_total <= m].xg.fillna(0).sum() if True else 0 for m in g.minute_total]
            fig.add_trace(go.Scatter(x=g.minute_total, y=cum, mode="markers", name=f"{team} goals",
                                     marker=dict(symbol="star", size=16, color=GOLD, line=dict(color=col, width=2)),
                                     text=[f"<b>{r.player_name}</b> {int(r.minute)}'{' (OG)' if r.isowngoal else ''}" for r in g.itertuples()],
                                     hovertemplate="%{text}<extra></extra>"))
    fig.add_vline(x=45, line=dict(color=THEME["ref"], dash="dot"))
    fig.add_vline(x=90, line=dict(color=THEME["grid"], dash="dot"))
    fig.update_xaxes(title="Minute")
    fig.update_yaxes(title="Cumulative xG")
    return style(fig, height=height, title="xG race")


def stat_bars(rows: list[tuple[str, float, float]], home: str, away: str, home_color=TEAM_A, away_color=TEAM_B, height=None) -> go.Figure:
    labels = [r[0] for r in rows]
    h = np.array([r[1] for r in rows], dtype=float)
    a = np.array([r[2] for r in rows], dtype=float)
    tot = h + a
    hs = np.where(tot > 0, h / np.where(tot == 0, 1, tot) * 100, 50)
    fig = go.Figure()
    fmt = lambda v: f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.2f}"
    fig.add_trace(go.Bar(y=labels, x=hs, orientation="h", marker=dict(color=home_color), name=home, text=[fmt(v) for v in h],
                         textposition="inside", insidetextanchor="start", textfont=dict(color="#06121f", size=12),
                         hovertemplate="%{y}: %{text}<extra>" + home + "</extra>"))
    fig.add_trace(go.Bar(y=labels, x=100 - hs, orientation="h", marker=dict(color=away_color), name=away, text=[fmt(v) for v in a],
                         textposition="inside", insidetextanchor="end", textfont=dict(color="#06121f", size=12),
                         hovertemplate="%{y}: %{text}<extra>" + away + "</extra>"))
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=height or (34 * len(rows) + 50), legend=True)


def radar(labels: list[str], values: list[float], name: str, color: str = TEAM_A, compare: tuple[str, list[float]] | None = None, height=380) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1], fill="toself", name=name,
                                  line=dict(color=color, width=2.5), fillcolor=rgba(color, "44")))
    if compare:
        fig.add_trace(go.Scatterpolar(r=compare[1] + compare[1][:1], theta=labels + labels[:1], fill="toself", name=compare[0],
                                      line=dict(color=TEAM_B, width=2.5), fillcolor=rgba(TEAM_B, "33")))
    fig.update_layout(polar=dict(bgcolor=THEME["panel2"],
                                 radialaxis=dict(range=[0, 100], gridcolor=THEME["border"], tickfont=dict(size=9), showline=False),
                                 angularaxis=dict(gridcolor=THEME["border"], tickfont=dict(size=11))))
    return style(fig, height=height, legend=bool(compare))


def xt_surface(grid: np.ndarray, height: int = 460, title: str | None = "Expected Threat surface") -> go.Figure:
    ny, nx = grid.shape
    fig = pitch(height=height, title=title)
    xs = (np.arange(nx) + 0.5) / nx * L
    ys = (np.arange(ny) + 0.5) / ny * W
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=grid, zsmooth="best", showscale=True, opacity=0.85,
                             colorscale=[[0, "rgba(15,59,42,0)"], [0.1, "rgba(34,211,238,0.25)"], [0.4, "rgba(250,204,21,0.6)"], [1, "rgba(239,68,68,0.95)"]],
                             colorbar=dict(title="xT", thickness=10, len=0.6),
                             hovertemplate="xT %{z:.3f}<extra></extra>"))
    attack_arrow(fig)
    return fig


def momentum(df: pd.DataFrame, home: str, away: str, goals: pd.DataFrame, window: int = 5, height: int = 330) -> go.Figure:
    """df: minute, team, threat. Home above the axis, away below."""
    mins = np.arange(0, int(df.minute.max()) + 2)
    fig = go.Figure()
    for team, sign, col in ((home, 1, TEAM_A), (away, -1, TEAM_B)):
        t = df[df.team == team].groupby("minute").threat.sum().reindex(mins, fill_value=0)
        sm = t.rolling(window, center=True, min_periods=1).mean() * sign
        fig.add_trace(go.Scatter(x=mins, y=sm, mode="lines", name=team, line=dict(color=col, width=2, shape="spline"),
                                 fill="tozeroy", fillcolor=rgba(col, "55")))
    for r in goals.itertuples():
        side = 1 if r.scorer_team == home else -1
        fig.add_trace(go.Scatter(x=[r.minute_total], y=[0.0], mode="markers", showlegend=False, marker=dict(symbol="star", size=16, color=GOLD, line=dict(color="#0b1220", width=1)),
                                 text=f"{r.player_name} {int(r.minute)}'", hovertemplate="%{text}<extra></extra>"))
    fig.add_vline(x=45, line=dict(color=THEME["ref"], dash="dot"))
    fig.update_xaxes(title="Minute")
    fig.update_yaxes(title="Threat (xT + xG, rolling)", zeroline=True, zerolinecolor=THEME["ref"])
    return style(fig, height=height, title="Match momentum")


# --------------------------------------------------------------------------- #
# Pitch Studio helpers
# --------------------------------------------------------------------------- #
def add_region(fig, x0, x1, y0, y1, color=GOLD, label: str | None = None):
    """Draw a selection rectangle given in 0-100 Opta units."""
    fig.add_shape(type="rect", x0=tx(x0), x1=tx(x1), y0=ty(y0), y1=ty(y1), line=dict(color=color, width=2.5, dash="dash"),
                  fillcolor=rgba(color, "22"), layer="above")
    if label:
        fig.add_annotation(x=tx((x0 + x1) / 2), y=ty(y1) + 1.6, text=f"<b>{label}</b>", showarrow=False, font=dict(size=11, color=gold_text() if color == GOLD else color))


CHANNELS = [("Right wing", 0, 20.4), ("Right half-space", 20.4, 36.5), ("Centre", 36.5, 63.5), ("Left half-space", 63.5, 79.6), ("Left wing", 79.6, 100)]


def flow_field(fig, p: pd.DataFrame, nx: int = 12, ny: int = 8, color_by: str = "Volume", min_n: int = 6):
    """Average pass direction per pitch cell: arrow = mean vector, length & colour = volume / xT / completion."""
    p = p[(p.event_type == "pass") & p.end_x.notna()]
    if p.empty:
        return fig
    ix = np.clip((p.x / 100 * nx).astype(int), 0, nx - 1)
    iy = np.clip((p.y / 100 * ny).astype(int), 0, ny - 1)
    g = p.assign(ix=ix, iy=iy, dx=(p.end_x - p.x) * L / 100, dy=(p.end_y - p.y) * W / 100).groupby(["ix", "iy"]).agg(
        n=("dx", "size"), dx=("dx", "mean"), dy=("dy", "mean"), xt=("xt", "mean"), comp=("ok", "mean")).reset_index()
    g = g[g.n >= min_n]
    if g.empty:
        return fig
    cw, ch = L / nx, W / ny
    metric = {"Volume": g.n, "Average xT per pass": g.xt.fillna(0), "Completion %": g.comp * 100}[color_by]
    bins = pd.qcut(metric.rank(method="first"), 4, labels=False)
    palette = ["#64748b", BLUE, GOLD, TEAM_B]
    names = ["Lowest quartile", "Q2", "Q3", "Highest quartile"]
    nmax = g.n.max()
    for b in range(4):
        sub = g[bins == b]
        if sub.empty:
            continue
        mag = np.hypot(sub.dx, sub.dy).replace(0, 1)
        length = cw * (0.35 + 0.6 * sub.n / nmax)
        cx, cy = (sub.ix + 0.5) * cw, (sub.iy + 0.5) * ch
        x0, y0 = cx - sub.dx / mag * length / 2, cy - sub.dy / mag * length / 2
        x1, y1 = cx + sub.dx / mag * length / 2, cy + sub.dy / mag * length / 2
        hov = [f"<b>{int(r.n)} passes</b><br>avg vector {r.dx:+.0f} m × {r.dy:+.0f} m<br>xT/pass {0 if pd.isna(r.xt) else r.xt:+.3f}<br>completion {r.comp * 100:.0f}%" for r in sub.itertuples()]
        _arrow_group(fig, x0.to_numpy(), y0.to_numpy(), x1.to_numpy(), y1.to_numpy(), palette[b], f"{color_by}: {names[b]}", hov, width=3.4, opacity=0.9)
    return fig


def sonar(p: pd.DataFrame, title: str = "", color: str = TEAM_A, height: int = 360, bins: int = 24) -> go.Figure:
    """Pass sonar: direction (0° = towards goal) vs number of passes; colour = mean pass length."""
    p = p[(p.event_type == "pass") & p.end_x.notna()]
    dx, dy = (p.end_x - p.x) * L / 100, (p.end_y - p.y) * W / 100
    ang = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
    width = 360 / bins
    b = ((ang + width / 2) // width % bins).astype(int)
    d = pd.DataFrame({"b": b, "len": np.hypot(dx, dy), "ok": p.ok}).groupby("b").agg(n=("len", "size"), len=("len", "mean"), ok=("ok", "mean")).reindex(range(bins), fill_value=0)
    fig = go.Figure(go.Barpolar(
        r=d.n, theta=np.arange(bins) * width, width=width * 0.92, marker=dict(color=d.len, colorscale=[[0, "#334155"], [0.5, color], [1, GOLD]], line=dict(color="#0b1220", width=0.5),
                                                                              colorbar=dict(title="avg m", thickness=8, len=0.6)),
        text=[f"{int(n)} passes · {l:.0f} m · {o * 100:.0f}% completed" for n, l, o in zip(d.n, d.len, d.ok)], hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(polar=dict(bgcolor=THEME["panel2"], angularaxis=dict(rotation=0, direction="counterclockwise", tickmode="array", tickvals=[0, 90, 180, 270],
                                                                                   ticktext=["Forward ▶", "Left", "Back", "Right"], gridcolor=THEME["border"]),
                                 radialaxis=dict(gridcolor=THEME["border"], tickfont=dict(size=9))))
    return style(fig, height=height, title=title or None, legend=False)


def voronoi_control(fig, pos_a: np.ndarray, pos_b: np.ndarray, color_a=TEAM_A, color_b=TEAM_B, res: float = 1.0):
    """Territory control from average positions: each point of the pitch belongs to the nearest player.
    pos_a / pos_b are (n,2) arrays in Opta 0-100 units, each in its own attacking frame (B is mirrored here)."""
    A = np.c_[pos_a[:, 0] * L / 100, pos_a[:, 1] * W / 100]
    B = np.c_[(100 - pos_b[:, 0]) * L / 100, (100 - pos_b[:, 1]) * W / 100]
    gx, gy = np.meshgrid(np.arange(0, L + res, res), np.arange(0, W + res, res))
    pts = np.c_[gx.ravel(), gy.ravel()]
    da = np.min(np.linalg.norm(pts[:, None, :] - A[None], axis=2), axis=1)
    db = np.min(np.linalg.norm(pts[:, None, :] - B[None], axis=2), axis=1)
    z = (db < da).astype(float).reshape(gx.shape)
    share_a = float((z == 0).mean() * 100)
    fig.add_trace(go.Heatmap(x=gx[0], y=gy[:, 0], z=z, showscale=False, hoverinfo="skip", opacity=0.9,
                             colorscale=[[0, rgba(color_a, "40")], [0.5, rgba(color_a, "40")], [0.5, rgba(color_b, "40")], [1, rgba(color_b, "40")]]))
    return share_a


def zone_matrix(p: pd.DataFrame, nx: int = 4, ny: int = 5, height: int = 380, value: str = "Share of passes") -> go.Figure:
    """Juego-de-Posición style grid (5 channels × 4 lines): share of passes started / avg xT."""
    fig = pitch(height=height)
    p = p[(p.event_type == "pass") & p.end_x.notna()]
    if p.empty:
        return fig
    edges_y = np.array([0, 20.4, 36.5, 63.5, 79.6, 100.0])
    edges_x = np.linspace(0, 100, nx + 1)
    ix = np.clip(np.searchsorted(edges_x, p.x, side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(edges_y, p.y, side="right") - 1, 0, ny - 1)
    d = p.assign(ix=ix, iy=iy).groupby(["ix", "iy"]).agg(n=("ok", "size"), xt=("xt", "mean"), comp=("ok", "mean")).reset_index()
    tot = d.n.sum()
    for r in d.itertuples():
        x0, x1, y0, y1 = edges_x[r.ix], edges_x[r.ix + 1], edges_y[r.iy], edges_y[r.iy + 1]
        val = {"Share of passes": r.n / tot * 100, "Average xT per pass": (0 if pd.isna(r.xt) else r.xt) * 1000, "Completion %": r.comp * 100}[value]
        label = {"Share of passes": f"{val:.1f}%", "Average xT per pass": f"{val / 1000:+.3f}", "Completion %": f"{val:.0f}%"}[value]
        fig.add_shape(type="rect", x0=tx(x0), x1=tx(x1), y0=ty(y0), y1=ty(y1), line=dict(color="rgba(255,255,255,0.25)", width=1),
                      fillcolor=f"rgba(250,204,21,{min(0.75, 0.08 + abs(val) / (max(1, d.n.max() / tot * 100) if value == 'Share of passes' else (100 if value == 'Completion %' else 60)) * 0.6):.2f})", layer="above")
        fig.add_annotation(x=tx((x0 + x1) / 2), y=ty((y0 + y1) / 2), text=f"<b>{label}</b>", showarrow=False, font=dict(size=12, color="#fff"))
    attack_arrow(fig)
    return fig


# --------------------------------------------------------------------------- #
# Atlas helpers (heat, difference heat, zone percentages, contours)
# --------------------------------------------------------------------------- #
def _hist(x, y, flip=False, bins=(36, 24), sigma=1.4):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    H, xe, ye = np.histogram2d(tx(x[m], flip), ty(y[m], flip), bins=bins, range=[[0, L], [0, W]])
    return gaussian_filter(H, sigma=sigma), xe, ye


def add_diff_heat(fig, xa, ya, xb, yb, flip_b=False, bins=(36, 24), sigma=1.6, name_a="A", name_b="B", color_a=TEAM_A, color_b=TEAM_B):
    """Difference of two normalised heat-maps: A-dominant zones in colour A, B-dominant in colour B."""
    Ha, xe, ye = _hist(xa, ya, False, bins, sigma)
    Hb, _, _ = _hist(xb, yb, flip_b, bins, sigma)
    Ha = Ha / max(Ha.sum(), 1e-9); Hb = Hb / max(Hb.sum(), 1e-9)
    D = Ha - Hb
    lim = max(abs(D).max(), 1e-9)
    z = D / lim
    fig.add_trace(go.Heatmap(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=z.T, zmin=-1, zmax=1, zsmooth="best", showscale=True, opacity=0.9,
                             colorscale=[[0, rgba(color_b, "ee")], [0.35, rgba(color_b, "55")], [0.5, "rgba(0,0,0,0)"], [0.65, rgba(color_a, "55")], [1, rgba(color_a, "ee")]],
                             colorbar=dict(title=f"{name_b} ← → {name_a}", thickness=10, len=0.6, tickvals=[-1, 0, 1], ticktext=[name_b, "even", name_a]),
                             hovertemplate="%{z:+.2f}<extra></extra>"))
    return fig


def add_zone_pct(fig, x, y, flip=False, nx=6, ny=5, color="#fff", metric="share", z=None):
    """Overlay a zone grid with the share (%) of events in each zone."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() == 0:
        return fig
    H, xe, ye = np.histogram2d(tx(x[m], flip), ty(y[m], flip), bins=(nx, ny), range=[[0, L], [0, W]])
    P = H / H.sum() * 100
    mx = P.max()
    for i in range(nx):
        for j in range(ny):
            fig.add_shape(type="rect", x0=xe[i], x1=xe[i + 1], y0=ye[j], y1=ye[j + 1], line=dict(color="rgba(255,255,255,0.25)", width=1),
                          fillcolor=f"rgba(250,204,21,{0.05 + 0.6 * P[i, j] / mx:.2f})", layer="above")
            fig.add_annotation(x=(xe[i] + xe[i + 1]) / 2, y=(ye[j] + ye[j + 1]) / 2, text=f"<b>{P[i, j]:.0f}%</b>", showarrow=False, font=dict(size=12, color=color))
    return fig


def add_contour(fig, x, y, flip=False, colorscale="YlOrRd", ncontours=12, opacity=0.8):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 5:
        return fig
    fig.add_trace(go.Histogram2dContour(x=tx(x[m], flip), y=ty(y[m], flip), colorscale=colorscale, ncontours=ncontours, showscale=False, opacity=opacity,
                                        contours=dict(coloring="fill", showlines=False), line=dict(width=0), hoverinfo="skip",
                                        histnorm="probability", xbins=dict(start=0, end=L, size=L / 30), ybins=dict(start=0, end=W, size=W / 20)))
    return fig


def avg_marker(fig, x, y, flip=False, text="avg position", color="#ffffff"):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() == 0:
        return fig
    fig.add_trace(go.Scatter(x=[float(np.mean(tx(x[m], flip)))], y=[float(np.mean(ty(y[m], flip)))], mode="markers+text", text=[text], textposition="top center", showlegend=False,
                             marker=dict(symbol="cross", size=14, color=color, line=dict(color="#0b1220", width=1)), textfont=dict(size=10, color=color), hoverinfo="skip"))
    return fig
