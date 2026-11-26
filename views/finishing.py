"""Finishing & shot placement: xG vs xGOT, who places the ball well."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    sh = data["shots"]
    sh = sh[~sh.is_shootout & ~sh.isowngoal & (sh.situation != "Penalty")]
    on = sh[sh.xgot.notna() & sh.result.isin(["Goal", "Saved", "Hit post"])].copy()
    st.title("🥅 Finishing & Shot Placement")
    st.caption("xG says how good the chance was; xGOT (expected goals on target) says how good the *placement* was once the shot was on target. "
               "Placement gain = xGOT − xG of the same on-target shots; goals above xGOT = beating the keeper more than the placement deserved.")
    ui.kpi_row([("On-target shots", f"{len(on):,}", f"{int(on.is_goal.sum())} goals", True), ("Total xG → xGOT", f"{on.xg.sum():.0f} → {on.xgot.sum():.0f}", f"gain {on.xgot.sum() - on.xg.sum():+.0f}"),
                ("Goals vs xGOT", f"{int(on.is_goal.sum())} vs {on.xgot.sum():.0f}", f"{on.is_goal.sum() - on.xgot.sum():+.0f}"), ("Avg xGOT per on-target shot", f"{on.xgot.mean():.3f}", f"xG {on.xg.mean():.3f}")])
    st.write("")
    t1, t2, t3 = st.tabs(["🏅 Finishers", "🎯 Placement map", "🌍 Teams & body parts"])
    p = on.groupby(["player_name", "team"]).agg(OnTarget=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum"), xGOT=("xgot", "sum")).reset_index()
    p["Placement gain"] = p.xGOT - p.xG
    p["Goals − xGOT"] = p.Goals - p.xGOT
    p["Gain / shot"] = p["Placement gain"] / p.OnTarget
    with t1:
        mn = st.slider("Min. on-target shots", 3, 15, 6, key="fi_min")
        d = p[p.OnTarget >= mn]
        a, b = st.columns([1.5, 1])
        with a:
            fig = px.scatter(d, x="xG", y="xGOT", text="player_name", size="OnTarget", color="Goals − xGOT", color_continuous_scale=["#ef4444", "#94a3b8", "#10b981"], color_continuous_midpoint=0)
            m_ = max(d.xG.max(), d.xGOT.max()) + 0.5
            fig.add_shape(type="line", x0=0, y0=0, x1=m_, y1=m_, line=dict(color=viz.ref(), dash="dash"))
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Chance quality (xG) vs placement quality (xGOT) – above the line = better placement", legend=False), key="fi_sc")
        with b:
            st.markdown("**Best placers** (xGOT gain per shot)")
            st.dataframe(d.sort_values("Gain / shot", ascending=False).head(10)[["player_name", "team", "OnTarget", "Gain / shot"]].round(3).rename(columns={"player_name": "Player", "team": "Team", "OnTarget": "On target"}), hide_index=True, width="stretch")
            st.markdown("**Beat the keeper most vs placement**")
            st.dataframe(d.sort_values("Goals − xGOT", ascending=False).head(10)[["player_name", "team", "Goals", "xGOT", "Goals − xGOT"]].round(2).rename(columns={"player_name": "Player", "team": "Team"}), hide_index=True, width="stretch")
        st.download_button("⬇️ Download finishing table (CSV)", p.round(3).to_csv(index=False).encode(), "wc2026_finishing.csv", "text/csv")
    with t2:
        c1, c2 = st.columns([1.2, 2])
        teams = ["All teams"] + sorted(on.team.unique())
        team = c1.selectbox("Team", teams, key="fi_team")
        pool = on if team == "All teams" else on[on.team == team]
        names = ["All players"] + pool.player_name.value_counts().index.tolist()
        pl = c2.selectbox("Player", names, key="fi_player")
        d = pool if pl == "All players" else pool[pool.player_name == pl]
        a, b = st.columns([1.3, 1])
        with a:
            ui.plot(viz.goalmouth(d, title=f"Placement – {pl if pl != 'All players' else team} ({len(d)} on-target shots)", height=360), key="fi_gm")
        with b:
            ui.plot(viz.goalmouth_zone_grid(d, title="Goals by goal-mouth zone", height=360), key="fi_grid")
        z = d.groupby("gm_zone").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xGOT=("xgot", "mean")).reset_index()
        z["Goal %"] = (z.Goals / z.Shots * 100).round(0)
        z["xGOT"] = z.xGOT.round(2)
        st.dataframe(z.rename(columns={"gm_zone": "Goal-mouth zone"}).sort_values("xGOT", ascending=False), hide_index=True, width="stretch")
        fig = viz.pitch(height=460, half=True, title="Where the on-target shots were taken (colour = xGOT)")
        fig.add_trace(go.Scatter(x=viz.tx(d.x_opta), y=viz.ty(d.y_opta), mode="markers", showlegend=False,
                                 marker=dict(size=9 + d.xg * 30, color=d.xgot, colorscale="YlOrRd", cmin=0, cmax=1, showscale=True, colorbar=dict(title="xGOT", thickness=10, len=0.6), line=dict(color="#0b1220", width=0.6), opacity=0.85),
                                 text=[f"{r.player_name} · xG {r.xg:.2f} · xGOT {r.xgot:.2f} · {r.result}" for r in d.itertuples()], hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="fi_map")
    with t3:
        a, b = st.columns(2)
        with a:
            t = on.groupby("team").agg(OnTarget=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum"), xGOT=("xgot", "sum")).reset_index()
            t["Placement gain"] = t.xGOT - t.xG
            t = t.sort_values("Placement gain")
            sel = pd.concat([t.head(8), t.tail(8)])
            fig = go.Figure(go.Bar(y=sel.team, x=sel["Placement gain"], orientation="h", marker_color=[viz.RED if v < 0 else viz.GREEN for v in sel["Placement gain"]]))
            ui.plot(viz.style(fig, height=470, title="Team placement gain (xGOT − xG)", legend=False), key="fi_team_bar")
        with b:
            bp = on.groupby("shotType").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "mean"), xGOT=("xgot", "mean")).reset_index()
            fig = go.Figure()
            fig.add_bar(x=bp.shotType, y=bp.xG, name="avg xG", marker_color=viz.TEAM_A)
            fig.add_bar(x=bp.shotType, y=bp.xGOT, name="avg xGOT", marker_color=viz.GOLD)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=470, title="By body part"), key="fi_bp")
        st.dataframe(t.round(2).rename(columns={"team": "Team"}).sort_values("Placement gain", ascending=False), hide_index=True, width="stretch", height=300)
