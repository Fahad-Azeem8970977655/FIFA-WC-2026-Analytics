"""Shared UI helpers: CSS, KPI cards, scoreboard header."""
from __future__ import annotations

import streamlit as st

_BASE = """
<style>
:root { %(vars)s }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }
h1, h2, h3 { letter-spacing: -0.01em; }
section[data-testid="stSidebar"] { background: %(sidebar)s; border-right:1px solid var(--line); }
.brand { display:flex; align-items:center; gap:.6rem; margin:.2rem 0 1rem 0; }
.brand .logo { font-size:1.9rem; }
.brand .t1 { font-weight:800; font-size:1.05rem; line-height:1.1; color:var(--text); }
.brand .t2 { color:var(--muted); font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; }
.kpi { background:linear-gradient(145deg,var(--card),var(--card2)); border:1px solid var(--line); border-radius:14px; padding:14px 16px; height:100%%; box-shadow:var(--shadow); }
.kpi .lbl { color:var(--muted); font-size:.66rem; text-transform:uppercase; letter-spacing:.02em; font-weight:600; white-space:normal; overflow-wrap:normal; word-break:normal; line-height:1.25; }
.kpi { min-width:0; }
.kpi .val { overflow-wrap:anywhere; }
.kpi .val { font-size:1.75rem; font-weight:800; line-height:1.15; margin-top:2px; color:var(--text); }
.kpi .sub { color:var(--muted); font-size:.78rem; margin-top:2px; }
.kpi.accent { border-color: var(--accent); }
.scoreboard { background:%(score_bg)s; border:1px solid var(--line); border-radius:18px; padding:18px 22px; margin-bottom:12px; box-shadow:var(--shadow); }
.scoreboard .meta { text-align:center; color:var(--muted); font-size:.78rem; letter-spacing:.09em; text-transform:uppercase; font-weight:600; }
.scoreboard .row { display:flex; align-items:center; justify-content:center; gap:28px; margin-top:6px; }
.scoreboard .team { font-size:1.7rem; font-weight:800; flex:1; color:var(--text); }
.scoreboard .team.h { text-align:right; } .scoreboard .team.a { text-align:left; }
.scoreboard .score { font-size:2.8rem; font-weight:900; padding:2px 22px; border-radius:12px; background:var(--chip); border:1px solid var(--line); white-space:nowrap; color:var(--text); }
.scoreboard .pens { text-align:center; color:var(--muted); font-size:.85rem; margin-top:6px; }
.goalline { display:flex; gap:10px; align-items:center; padding:7px 10px; border-radius:10px; background:var(--chip); margin-bottom:6px; font-size:.88rem; color:var(--text); }
.goalline .min { font-weight:800; color:var(--gold); min-width:44px; }
.goalline .sub { color:var(--muted); font-size:.78rem; }
.pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.7rem; font-weight:700; border:1px solid var(--line); background:var(--chip); margin-right:4px; }
.pill.gold { color:var(--gold); border-color:var(--gold); } .pill.cyan { color:var(--cyan); border-color:var(--cyan); }
.pill.org { color:var(--org); border-color:var(--org); } .pill.green { color:var(--green); border-color:var(--green); }
.note { color:var(--muted); font-size:.82rem; }
div[data-testid="stTabs"] button[role="tab"] { font-weight:600; }
.insight { border-left:3px solid var(--accent); background:var(--insight); padding:10px 14px; border-radius:0 10px 10px 0; margin:6px 0 10px 0; font-size:.9rem; color:var(--text); }
</style>
"""

_VARS = {
    "dark": dict(vars="--card:#111a2e; --card2:#15213a; --line:rgba(255,255,255,.10); --accent:#22d3a6; --muted:#9fb3c8; --text:#e6edf7; --chip:rgba(255,255,255,.05); "
                      "--gold:#fbbf24; --cyan:#22d3ee; --org:#fb923c; --green:#22d3a6; --insight:rgba(34,211,166,.08); --shadow:none;",
                 sidebar="linear-gradient(180deg,#0d1627 0%,#0b1220 100%)",
                 score_bg="radial-gradient(1200px 200px at 50% -40%, rgba(34,211,166,.18), transparent), linear-gradient(145deg,#111a2e,#0e1730)"),
    "light": dict(vars="--card:#ffffff; --card2:#f1f5fb; --line:rgba(15,23,42,.14); --accent:#0891b2; --muted:#475569; --text:#0f172a; --chip:rgba(15,23,42,.05); "
                       "--gold:#b45309; --cyan:#0e7490; --org:#c2410c; --green:#047857; --insight:rgba(8,145,178,.08); --shadow:0 1px 3px rgba(15,23,42,.08);",
                  sidebar="linear-gradient(180deg,#f4f7fc 0%,#e9eff8 100%)",
                  score_bg="radial-gradient(1200px 200px at 50% -40%, rgba(8,145,178,.14), transparent), linear-gradient(145deg,#ffffff,#eef3fb)"),
}


def detect_theme() -> str:
    """'light' or 'dark' – the active Streamlit theme (override with ?theme=light|dark in the URL)."""
    try:
        q = st.query_params.get("theme")
        if q in ("light", "dark"):
            return q
    except Exception:  # noqa: BLE001
        pass
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:  # noqa: BLE001
        pass
    return "dark"


def inject_css() -> str:
    from core import viz
    mode = detect_theme()
    viz.set_theme(mode)
    st.session_state["_theme"] = mode
    st.markdown(_BASE % _VARS[mode], unsafe_allow_html=True)
    return mode


def kpi(label: str, value, sub: str = "", accent: bool = False):
    st.markdown(
        f'<div class="kpi {"accent" if accent else ""}"><div class="lbl">{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple]):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        with c:
            kpi(*it)


def scoreboard(m):
    pens = ""
    if m.went_to_penalties:
        pens = f'<div class="pens">Penalties: {int(m.home_pens)} – {int(m.away_pens)} · Winner: <b>{m.winner}</b></div>'
    grp = f" · Group {m.group}" if m.group else ""
    st.markdown(
        f'<div class="scoreboard"><div class="meta">{m.stage}{grp} · {m.date} · {m.match_key}</div>'
        f'<div class="row"><div class="team h">{m.home_team}</div>'
        f'<div class="score">{int(m.home_goals)} – {int(m.away_goals)}</div>'
        f'<div class="team a">{m.away_team}</div></div>{pens}</div>',
        unsafe_allow_html=True,
    )


def insight(text: str):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(f"### {title}")
    if sub:
        st.markdown(f'<div class="note">{sub}</div>', unsafe_allow_html=True)



_LOOKUP: dict = {}


def _lookup():
    if not _LOOKUP:
        import os
        import pandas as pd
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        try:
            pl = pd.read_csv(os.path.join(d, "dim_players.csv"), encoding="utf-8-sig", usecols=["player_name", "national_team", "club"])
            _LOOKUP["players"] = set(pl.player_name.dropna().astype(str))
            _LOOKUP["teams"] = set(pl.national_team.dropna().astype(str))
            _LOOKUP["clubs"] = set(pl.club.dropna().astype(str))
        except Exception:
            _LOOKUP.update(players=set(), teams=set(), clubs=set())
    return _LOOKUP


def _cat_name(vals):
    import re
    v = [str(x) for x in vals if x is not None]
    if not v:
        return None
    lk = _lookup()

    def frac(pred):
        return sum(1 for x in v if pred(x)) / len(v)

    if frac(lambda x: x in lk["teams"]) >= 0.7:
        return "Team"
    if frac(lambda x: x in lk["players"]) >= 0.7:
        return "Player"
    if frac(lambda x: x in lk["clubs"]) >= 0.7:
        return "Club"
    if frac(lambda x: re.match(r"^\d+\s*[–-]\s*\d+", x) is not None or x.endswith("'") or re.match(r"^\d+\+?$", x) is not None) >= 0.7:
        return "Minute band"
    if frac(lambda x: re.match(r"^M\d{3}", x) is not None or " vs " in x or " v " in x or " · " in x) >= 0.7:
        return "Match"
    if frac(lambda x: x in {"GK", "DEF", "MID", "FWD", "Goalkeeper", "Defender", "Midfielder", "Forward"}) >= 0.7:
        return "Position"
    return None


_TITLE_HINTS = [
    (r"percentile|metric|traits|style DNA|drives a goal|^$", "Metric"),
    (r"body part", "Body part"), (r"situation", "Situation of play"), (r"origin zone|zone", "Zone"),
    (r"shot distance|distance", "Shot distance"), (r"third", "Pitch third"), (r"channel", "Channel"),
    (r"rest", "Rest period"), (r"role", "Role"), (r"sequences end", "How the sequence ended"),
    (r"move began", "Where the move started"), (r"outcome", "Outcome"), (r"creator . finisher", "Creator → finisher"),
    (r"field tilt|ppda|forward pass|passes / min|possession|xg / 90", "Game state"),
    (r"teams?\b|team ", "Team"),
    (r"player|scorer|creator|carriers|golden|playmaker|defenders|dribbled|top 20|keepers|hubs|assist|creating actions|turnovers", "Player"),
]


def _hint_name(ttl: str):
    import re
    for pat, nm in _TITLE_HINTS:
        if re.search(pat, ttl or "", re.I):
            return nm
    return None


def _short(t: str, n: int = 46) -> str:
    t = t.replace("<b>", "").replace("</b>", "")
    if len(t) > n and " – " in t:
        t = t.split(" – ")[0]
    return t if len(t) <= n else t[: n - 1] + "…"


def autolabel(fig):
    """Give every visible, untitled axis a proper label (value axis from the chart/series name, category axis from the data)."""
    lay = fig.layout
    if lay.yaxis.scaleanchor == "x" or not fig.data:
        return
    types = {t.type for t in fig.data}
    if not types <= {"bar", "box", "scatter", "violin", "histogram"}:
        return
    ttl = title_of(lay)
    t0 = fig.data[0]
    horiz = getattr(t0, "orientation", None) == "h"
    names = [t.name for t in fig.data if getattr(t, "name", None)]
    val = _short(names[0]) if len(fig.data) == 1 and names else (_short(ttl) if ttl else None)
    if "bar" in types or "box" in types or "violin" in types:
        cat_ax, val_ax = ("y", "x") if horiz else ("x", "y")
    else:
        cat_ax, val_ax = "x", "y"
    axes = {"x": lay.xaxis, "y": lay.yaxis}
    if axes[val_ax].visible is not False and not (axes[val_ax].title and axes[val_ax].title.text) and val:
        fig.update_layout(**{f"{val_ax}axis_title_text": val})
    if axes[cat_ax].visible is not False and not (axes[cat_ax].title and axes[cat_ax].title.text):
        vals = list(getattr(t0, cat_ax, None) if getattr(t0, cat_ax, None) is not None else [])
        if vals and all(isinstance(x, str) for x in vals[:20]):
            nm = _cat_name(vals) or _hint_name(ttl)
            if nm:
                fig.update_layout(**{f"{cat_ax}axis_title_text": nm})


def title_of(lay):
    return (lay.title.text or '') if lay.title is not None else ''


def tidy(fig):
    """Global label/overlap hygiene applied to every chart: title above legend above plot,
    axis titles never collide with tick labels or the chart title, margins grow to fit."""
    try:
        autolabel(fig)
    except Exception:
        pass
    lay = fig.layout
    title = (lay.title.text or "") if lay.title is not None else ""
    n_traces_named = sum(1 for t in fig.data if getattr(t, "showlegend", None) is not False and getattr(t, "name", None))
    legend_on = bool(lay.showlegend is not False and n_traces_named > 1) and (lay.legend.orientation in (None, "h"))
    top = 12
    if title:
        top += 30
    if legend_on:
        top += 26
    m = lay.margin
    t_cur = m.t if m.t is not None else 0
    fig.update_layout(margin=dict(t=max(t_cur, top), pad=0))
    if title:
        fig.update_layout(title=dict(x=0.01, xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=6)))
    if legend_on:
        fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", yref="paper",
                                      font=dict(size=11), tracegroupgap=2, itemwidth=30))
    for ax in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        if ax.visible is False:
            continue
        ax.update(automargin=True)
        if ax.title is not None and ax.title.text:
            ax.update(title_standoff=10)
    return fig


def plot(fig, key: str | None = None):
    st.plotly_chart(tidy(fig), width="stretch", config={"displayModeBar": False}, key=key)
