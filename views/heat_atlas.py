"""Heatmap Atlas – heat-maps of every event type for any team, player or match, with comparison modes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from views.pitch_common import scope

KINDS = {
    "All on-ball actions": lambda e: e[e.event_type.isin(["pass", "touch", "dribble", "shot"])],
    "Pass origins": lambda e: e[(e.event_type == "pass")],
    "Pass destinations (completed)": lambda e: e[(e.event_type == "pass") & e.ok & e.end_x.notna()].assign(x=lambda d: d.end_x, y=lambda d: d.end_y),
    "Touches & dribbles": lambda e: e[e.event_type.isin(["touch", "dribble"])],
    "Successful dribbles": lambda e: e[(e.event_type == "dribble") & e.ok],
    "Shots": lambda e: e[e.event_type == "shot"],
    "Tackles": lambda e: e[e.event_type == "tackle"],
    "Interceptions": lambda e: e[e.event_type == "interception"],
    "Ball recoveries": lambda e: e[(e.event_type == "recovery") & e.ok],
    "Clearances": lambda e: e[e.event_type == "clearance"],
    "Aerial duels": lambda e: e[e.event_type == "aerial"],
    "Fouls committed": lambda e: e[(e.event_type == "foul") & ~e.ok],
    "Failed passes (turnovers)": lambda e: e[(e.event_type == "pass") & ~e.ok],
    "Key passes": lambda e: e[(e.event_type == "pass") & e.is_key_pass],
}
STYLES = ["Smooth heat", "Zone grid %", "Contour"]


def _draw(df, style, show_pts, title, height=560, half=False, key=""):
    fig = viz.pitch(height=height, title=title, half=half)
    if style == "Smooth heat":
        viz.add_heat(fig, df.x, df.y, sigma=1.4)
    elif style == "Zone grid %":
        viz.add_zone_pct(fig, df.x, df.y)
    else:
        viz.add_contour(fig, df.x, df.y)
    if show_pts and len(df):
        s = df.sample(min(len(df), 700), random_state=1)
        fig.add_trace(go.Scatter(x=viz.tx(s.x), y=viz.ty(s.y), mode="markers", showlegend=False, marker=dict(size=4, color="#fff", opacity=0.35),
                                 text=[f"{r.player_name} · {int(r.minute)}'" for r in s.itertuples()], hovertemplate="%{text}<extra></extra>"))
    viz.avg_marker(fig, df.x, df.y)
    viz.attack_arrow(fig)
    return fig


def _stats(df):
    if df.empty:
        st.info("No events.")
        return
    thirds = pd.cut(df.x, [-1, 33.3, 66.7, 101], labels=["Own third", "Middle third", "Final third"]).value_counts(normalize=True).reindex(["Own third", "Middle third", "Final third"]) * 100
    chan = pd.cut(df.y, [-1, 20.4, 36.5, 63.5, 79.6, 101], labels=["Right wing", "R half-space", "Centre", "L half-space", "Left wing"]).value_counts(normalize=True).reindex(["Right wing", "R half-space", "Centre", "L half-space", "Left wing"]) * 100
    ui.kpi("Events", f"{len(df):,}", f"avg x {df.x.mean():.0f} · avg y {df.y.mean():.0f}", True)
    st.write("")
    fig = go.Figure(go.Bar(x=thirds.index, y=thirds.values, marker_color=[viz.BLUE, viz.GOLD, viz.TEAM_B], text=[f"{v:.0f}%" for v in thirds.values], textposition="outside"))
    ui.plot(viz.style(fig, height=210, title="By third", legend=False), key=f"ha_third_{len(df)}_{df.x.sum():.0f}")
    fig = go.Figure(go.Bar(x=chan.index, y=chan.values, marker_color=["#60a5fa", "#a78bfa", "#fbbf24", "#a78bfa", "#60a5fa"], text=[f"{v:.0f}%" for v in chan.values], textposition="outside"))
    ui.plot(viz.style(fig, height=210, title="By channel (right → left)", legend=False), key=f"ha_chan_{len(df)}_{df.y.sum():.0f}")


def render(data):
    st.title("🔥 Heatmap Atlas")
    st.caption("Heat-maps of any event type for a team, player or match – all in the team's own attacking frame (▶). Compare two scopes side-by-side or as a difference map.")
    t1, t2 = st.tabs(["🔥 Event heat-maps", "📡 Tracking-style presence (provider)"])
    with t1:
        mode = st.radio("Mode", ["Single", "Side-by-side", "Difference (A − B)"], horizontal=True, key="ha_mode")
        c1, c2, c3 = st.columns([1.6, 1.2, 1.2])
        kind = c1.selectbox("Event type", list(KINDS), key="ha_kind")
        style = c2.radio("Style", STYLES, horizontal=True, key="ha_style")
        pts = c3.checkbox("Overlay event points", False, key="ha_pts")
        st.markdown("**Scope A**")
        eA, lA, _ = scope(data, "ha_a", default_team="Spain")
        dA = KINDS[kind](eA)
        if mode == "Single":
            a, b = st.columns([2.6, 1])
            with a:
                ui.plot(_draw(dA, style, pts, f"{lA} – {kind.lower()}"), key="ha_single")
            with b:
                _stats(dA)
        else:
            st.markdown("**Scope B**")
            eB, lB, _ = scope(data, "ha_b", default_team="Argentina")
            dB = KINDS[kind](eB)
            if mode == "Side-by-side":
                a, b = st.columns(2)
                with a:
                    ui.plot(_draw(dA, style, pts, f"A · {lA}", height=480), key="ha_sa")
                with b:
                    ui.plot(_draw(dB, style, pts, f"B · {lB}", height=480), key="ha_sb")
                k1, k2 = st.columns(2)
                with k1:
                    ui.kpi("A events", f"{len(dA):,}", f"avg position ({dA.x.mean():.0f}, {dA.y.mean():.0f})" if len(dA) else "")
                with k2:
                    ui.kpi("B events", f"{len(dB):,}", f"avg position ({dB.x.mean():.0f}, {dB.y.mean():.0f})" if len(dB) else "")
            else:
                fig = viz.pitch(height=600, title=f"Where A does more (cyan) vs B (orange) – {kind.lower()}")
                viz.add_diff_heat(fig, dA.x, dA.y, dB.x, dB.y, name_a="A", name_b="B")
                viz.attack_arrow(fig)
                ui.plot(fig, key="ha_diff")
                st.caption(f"A = {lA} ({len(dA):,} events) · B = {lB} ({len(dB):,} events). Maps are normalised to each scope's own volume, so differences show *where* – not *how much*.")
    with t2:
        heat = data["heat"]
        st.caption("Heat points from the provider's tracking-style feed (all presence on the pitch, on and off the ball).")
        c1, c2, c3 = st.columns([1.3, 1.6, 1.6])
        teams = sorted(heat.team.dropna().unique())
        team = c1.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="hp_team")
        h = heat[heat.team == team]
        names = h.player_name.dropna().value_counts().index.tolist()
        pl = c2.selectbox("Player", ["Whole team"] + names, key="hp_player")
        if pl != "Whole team":
            h = h[h.player_name == pl]
        view = c3.radio("Show", ["Combined", "Match by match"], horizontal=True, key="hp_view")
        if view == "Combined":
            fig = viz.pitch(height=560, title=f"{pl if pl != 'Whole team' else team} – presence heat-map ({len(h):,} points)")
            viz.add_heat(fig, h.x, h.y, sigma=1.4, opacity=0.9)
            viz.avg_marker(fig, h.x, h.y)
            viz.attack_arrow(fig)
            ui.plot(fig, key="hp_comb")
        else:
            mks = sorted(h.match_key.unique())[:8]
            cols = st.columns(2)
            for i, mk in enumerate(mks):
                with cols[i % 2]:
                    hm = h[h.match_key == mk]
                    fig = viz.pitch(height=320, title=f"{mk} ({len(hm):,} pts)")
                    viz.add_heat(fig, hm.x, hm.y, sigma=1.4, opacity=0.9)
                    viz.attack_arrow(fig)
                    ui.plot(fig, key=f"hp_m_{mk}")
