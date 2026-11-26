"""Game-state analysis: how teams behave when leading, level and trailing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import STATES, summarise_state

COL = {"Leading": viz.GREEN, "Level": viz.GOLD, "Trailing": viz.RED}
METRICS = ["Possession %", "Passes / min", "xG / 90", "Shots / 90", "Field tilt %", "Forward pass %", "Avg pass length (m)", "PPDA", "xT / 90"]


def render(data):
    g, ev = data["gstate"], data["ev"]
    st.title("🎚️ Game State")
    st.caption("State = whether a team is leading, level or trailing at the moment of each event (exact goal times where available). "
               "Possession is share of passes; per-90 values are scaled by the minutes spent in that state.")
    teams = ["All teams"] + sorted(g.team.unique())
    c1, c2 = st.columns([1.2, 3])
    team = c1.selectbox("Team", teams, key="gsx_team")
    d = g if team == "All teams" else g[g.team == team]
    s = summarise_state(d).reindex(STATES)
    tot = s.Minutes.sum()
    ui.kpi_row([("Minutes leading", f"{s.loc['Leading', 'Minutes'] / tot * 100:.0f}%", f"{s.loc['Leading', 'Minutes']:.0f} min", True), ("Minutes level", f"{s.loc['Level', 'Minutes'] / tot * 100:.0f}%", f"{s.loc['Level', 'Minutes']:.0f} min"),
                ("Minutes trailing", f"{s.loc['Trailing', 'Minutes'] / tot * 100:.0f}%", f"{s.loc['Trailing', 'Minutes']:.0f} min"),
                ("Possession when trailing", f"{s.loc['Trailing', 'Possession %']:.0f}%", f"leading {s.loc['Leading', 'Possession %']:.0f}%"),
                ("xG/90 when trailing", f"{s.loc['Trailing', 'xG / 90']:.2f}", f"leading {s.loc['Leading', 'xG / 90']:.2f}")])
    st.write("")
    t1, t2, t3 = st.tabs(["📊 By game state", "🏆 Who chases / who protects", "🗺️ Where play moves"])
    with t1:
        cols = st.columns(3)
        for i, m in enumerate(["Possession %", "xG / 90", "Passes / min", "Field tilt %", "Forward pass %", "PPDA"]):
            with cols[i % 3]:
                fig = go.Figure(go.Bar(x=STATES, y=s[m].values, marker_color=[COL[x] for x in STATES], text=[f"{v:.1f}" if pd.notna(v) else "" for v in s[m].values], textposition="outside"))
                ui.plot(viz.style(fig, height=260, title=m, legend=False), key=f"gsx_{m}")
        st.dataframe(s.round(2).reset_index().rename(columns={"state": "State"}), hide_index=True, width="stretch")
        st.download_button("⬇️ Download (CSV)", s.round(3).reset_index().to_csv(index=False).encode(), "wc2026_game_state.csv", "text/csv")
    with t2:
        rows = []
        for t, dt in g.groupby("team"):
            ss = summarise_state(dt)
            if not set(STATES) <= set(ss.index) or ss.loc["Trailing", "Minutes"] < 15 or ss.loc["Leading", "Minutes"] < 15:
                continue
            rows.append(dict(Team=t, **{"Possession lead − level": ss.loc["Leading", "Possession %"] - ss.loc["Level", "Possession %"], "xG/90 trailing − level": ss.loc["Trailing", "xG / 90"] - ss.loc["Level", "xG / 90"],
                                         "Tempo trailing − level": ss.loc["Trailing", "Passes / min"] - ss.loc["Level", "Passes / min"], "xG/90 leading": ss.loc["Leading", "xG / 90"], "Min trailing": ss.loc["Trailing", "Minutes"], "Min leading": ss.loc["Leading", "Minutes"]}))
        r = pd.DataFrame(rows)
        a, b = st.columns(2)
        with a:
            fig = px.scatter(r, x="Possession lead − level", y="xG/90 trailing − level", text="Team", size="Min trailing", color="xG/90 leading", color_continuous_scale="Tealgrn")
            fig.add_hline(y=0, line=dict(color=viz.ref(), dash="dash")); fig.add_vline(x=0, line=dict(color=viz.ref(), dash="dash"))
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Ahead: keep the ball (→)  ·  Behind: create more (↑)", legend=False), key="gsx_sc")
        with b:
            top = r.sort_values("xG/90 trailing − level", ascending=False)
            st.markdown("**Best at chasing a game** (xG/90 trailing − level)")
            st.dataframe(top.head(8)[["Team", "xG/90 trailing − level", "Tempo trailing − level"]].round(2), hide_index=True, width="stretch")
            st.markdown("**Most likely to park the bus when ahead** (possession drop)")
            st.dataframe(r.sort_values("Possession lead − level").head(8)[["Team", "Possession lead − level", "xG/90 leading"]].round(2), hide_index=True, width="stretch")
    with t3:
        sel = st.selectbox("Team (pitch maps)", sorted(ev.team.unique()), key="gsx_pteam")
        cols = st.columns(3)
        e = ev[(ev.team == sel) & (ev.period_ord < 5)]
        for col, s_ in zip(cols, STATES):
            with col:
                p = e[(e.state == s_) & e.event_type.isin(["pass", "touch", "dribble", "shot"])]
                fig = viz.pitch(height=330, title=f"{s_} – on-ball activity")
                viz.add_heat(fig, p.x, p.y, sigma=1.3)
                viz.attack_arrow(fig)
                ui.plot(fig, key=f"gsx_heat_{s_}")
        cols = st.columns(3)
        for col, s_ in zip(cols, STATES):
            with col:
                sh = data["shots"]
                es = e[(e.state == s_) & (e.event_type == "shot")]
                fig = viz.pitch(height=330, half=True, title=f"{s_} – shots ({len(es)})")
                fig.add_trace(go.Scatter(x=viz.tx(es.x), y=viz.ty(es.y), mode="markers", showlegend=False, marker=dict(size=8 + es.xg.fillna(0.05) * 35, color=[viz.GOLD if g_ else COL[s_] for g_ in es.is_goal], opacity=0.85, line=dict(color="#0b1220", width=1)),
                                         text=[f"{r.player_name} · xG {0 if pd.isna(r.xg) else r.xg:.2f}" for r in es.itertuples()], hovertemplate="%{text}<extra></extra>"))
                viz.attack_arrow(fig)
                ui.plot(fig, key=f"gsx_shots_{s_}")
