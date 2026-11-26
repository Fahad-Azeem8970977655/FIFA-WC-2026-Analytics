"""Territory & Dominance – who controls which part of the pitch, by zone and by period of the match."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

BANDS = {"Full match": (0, 200), "0–15": (0, 14), "16–30": (15, 29), "31–45": (30, 44), "46–60": (45, 59), "61–75": (60, 74), "76–90": (75, 89), "90+ / ET": (90, 200)}
MEASURES = {"All on-ball actions": ["pass", "touch", "dribble", "shot"], "Passes": ["pass"], "Touches & dribbles": ["touch", "dribble"], "Defensive actions": ["tackle", "interception", "recovery", "clearance"]}


def _mirror(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    e["x"], e["y"] = 100 - e.x, 100 - e.y
    if "end_x" in e:
        e["end_x"], e["end_y"] = 100 - e.end_x, 100 - e.end_y
    return e


def _cells(h: pd.DataFrame, a: pd.DataFrame, nx: int, ny: int):
    """Home share per cell, with away mirrored into the home frame."""
    def grid(d):
        ix = np.clip((d.x / 100 * nx).astype(int), 0, nx - 1); iy = np.clip((d.y / 100 * ny).astype(int), 0, ny - 1)
        G = np.zeros((nx, ny)); np.add.at(G, (ix, iy), 1); return G
    H, A = grid(h), grid(_mirror(a))
    tot = H + A
    share = np.divide(H, tot, out=np.full_like(H, 0.5), where=tot > 0)
    return share, tot


def _dominance_fig(share, tot, home, away, nx, ny, title, height=460, labels=True):
    fig = viz.pitch(height=height, title=title)
    cw, ch = viz.L / nx, viz.W / ny
    vmax = max(tot.max(), 1)
    for i in range(nx):
        for j in range(ny):
            s, t = share[i, j], tot[i, j]
            if t == 0:
                continue
            strength = abs(s - 0.5) * 2
            alpha = (0.12 + 0.7 * strength) * (0.4 + 0.6 * min(1, t / vmax * 2))
            col = f"rgba(34,211,238,{alpha:.2f})" if s >= 0.5 else f"rgba(249,115,22,{alpha:.2f})"
            fig.add_shape(type="rect", x0=i * cw, x1=(i + 1) * cw, y0=j * ch, y1=(j + 1) * ch, fillcolor=col, line=dict(color="rgba(255,255,255,0.15)", width=1), layer="above")
            if labels:
                fig.add_annotation(x=(i + 0.5) * cw, y=(j + 0.5) * ch, text=f"{max(s, 1 - s) * 100:.0f}%", showarrow=False, font=dict(size=10, color="#fff"))
    viz.label_teams(fig, home, away)
    return fig


def render(data):
    ev, m, shots = data["ev"], data["matches"], data["shots"]
    st.title("🗺️ Territory & Dominance")
    st.caption("Who controls which part of the pitch? Each zone is coloured for the side with the larger share of actions there (cyan = home, orange = away). "
               "The away team is mirrored so both teams share one pitch – home attacks ▶, away ◀.")
    labels = m.sort_values("kickoff_utc").label.tolist()
    st.session_state.setdefault("tr_match", m[m.stage.astype(str) == "Final"].label.iloc[0])
    lab = st.selectbox("Match", labels, key="tr_match")
    mr = m[m.label == lab].iloc[0]
    mk, home, away = mr.match_key, mr.home_team, mr.away_team
    e = ev[(ev.match_key == mk) & (ev.period_ord < 5)]
    ui.scoreboard(mr)
    c1, c2, c3 = st.columns([1.6, 1.6, 1])
    measure = c1.selectbox("Measure", list(MEASURES), key="tr_measure")
    band = c2.select_slider("Time window", list(BANDS), key="tr_band")
    grid = c3.selectbox("Grid", ["12 × 8", "8 × 5", "16 × 10"], key="tr_grid")
    nx, ny = [int(v) for v in grid.split(" × ")]
    e = e[e.event_type.isin(MEASURES[measure])]
    lo, hi = BANDS[band]
    ew = e[(e.minute >= lo) & (e.minute <= hi)]
    eh, ea = ew[ew.team == home], ew[ew.team == away]
    share, tot = _cells(eh, ea, nx, ny)
    # territory metrics
    pa_h, pa_a = eh[eh.event_type == "pass"], ea[ea.event_type == "pass"]
    ft_h, ft_a = (pa_h.x >= 66.7).sum(), (pa_a.x >= 66.7).sum()
    ctrl = float(np.sum(share * tot) / max(tot.sum(), 1) * 100)
    ui.kpi_row([("Pitch control (action share)", f"{ctrl:.0f}% – {100 - ctrl:.0f}%", f"{home} – {away}", True), ("Field tilt", f"{ft_h / max(ft_h + ft_a, 1) * 100:.0f}% – {ft_a / max(ft_h + ft_a, 1) * 100:.0f}%", "final-third passes"),
                ("Avg action height", f"{eh.x.mean():.0f} – {ea.x.mean():.0f}", "x (higher = further forward)"), ("Zones won", f"{int((share > 0.5).sum())} – {int(((share < 0.5) & (tot > 0)).sum())}", f"of {nx * ny}")])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["🗺️ Dominance map", "⏱️ Timeline (6 windows)", "🌀 Pass flow by team", "🔥 Heat difference"])
    with t1:
        fig = _dominance_fig(share, tot, home, away, nx, ny, f"Zone dominance – {band} · {measure.lower()}", height=580)
        viz.avg_marker(fig, eh.x, eh.y, text=f"{home[:3].upper()} avg", color=viz.TEAM_A)
        viz.avg_marker(fig, ea.x, ea.y, flip=True, text=f"{away[:3].upper()} avg", color=viz.TEAM_B)
        ui.plot(fig, key="tr_dom")
    with t2:
        cols = st.columns(3)
        wins = [b for b in BANDS if b not in ("Full match",)]
        for i, b in enumerate(wins[:6]):
            lo_, hi_ = BANDS[b]
            ww = e[(e.minute >= lo_) & (e.minute <= hi_)]
            s_, t_ = _cells(ww[ww.team == home], ww[ww.team == away], 8, 5)
            with cols[i % 3]:
                c = float(np.sum(s_ * t_) / max(t_.sum(), 1) * 100)
                ui.plot(_dominance_fig(s_, t_, home, away, 8, 5, f"{b} · {home[:3].upper()} {c:.0f}% – {100 - c:.0f}%", height=300, labels=False), key=f"tr_tl_{b}")
        # control curve
        mins = np.arange(0, int(e.minute.max()) + 1, 5)
        pts = []
        for mn in mins:
            ww = e[(e.minute >= mn) & (e.minute < mn + 5)]
            s_, t_ = _cells(ww[ww.team == home], ww[ww.team == away], 8, 5)
            pts.append(float(np.sum(s_ * t_) / max(t_.sum(), 1) * 100) if t_.sum() else np.nan)
        fig = go.Figure(go.Scatter(x=mins, y=pts, mode="lines+markers", line=dict(color=viz.TEAM_A, width=3, shape="spline"), fill="tozeroy", fillcolor="rgba(34,211,238,0.15)"))
        fig.add_hline(y=50, line=dict(color=viz.ref(), dash="dash"))
        gs = shots[(shots.match_key == mk) & shots.is_goal & ~shots.is_shootout]
        for r in gs.itertuples():
            fig.add_vline(x=r.minute_total, line=dict(color=viz.GOLD, dash="dot"))
        fig.update_yaxes(range=[0, 100], title=f"{home} pitch control %")
        fig.update_xaxes(title="Minute (5-minute windows; gold = goals)")
        ui.plot(viz.style(fig, height=280, title="Territorial control through the match", legend=False), key="tr_curve")
    with t3:
        a, b = st.columns(2)
        for col, d, t, flip in ((a, eh, home, False), (b, ea, away, True)):
            with col:
                p = d[(d.event_type == "pass") & d.end_x.notna() & d.ok]
                p = _mirror(p) if flip else p
                fig = viz.pitch(height=470, title=f"{t} – average pass direction per zone ({len(p)} completed)")
                viz.flow_field(fig, p.assign(xt=p.xt), nx=10, ny=6, color_by="Volume", min_n=3)
                if flip:
                    viz.attack_arrow(fig, flip=True)
                else:
                    viz.attack_arrow(fig)
                ui.plot(fig, key=f"tr_flow_{t}")
    with t4:
        fig = viz.pitch(height=580, title=f"Where {home} (cyan) vs {away} (orange) are more active – {band}")
        viz.add_diff_heat(fig, eh.x, eh.y, 100 - ea.x, 100 - ea.y, name_a=home, name_b=away)
        viz.attack_arrow(fig)
        ui.plot(fig, key="tr_diff")
        st.caption("Away is mirrored into the home frame and each side's heat-map is normalised by its own volume.")
