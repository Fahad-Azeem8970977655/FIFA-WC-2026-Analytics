"""Physical output & ball carrying."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    totals, players, tm, ev = data["totals"], data["players"], data["tm"], data["ev"]
    st.title("🏃 Physical Output & Ball Carrying")
    t = totals.merge(players[["player_key", "age_at_tournament_start", "primary_position"]], on="player_key", how="left")
    t = t[t.minutes >= 180].copy()
    t["km90"] = t.ss_kilometers_covered / t.minutes * 90
    t["sprints90"] = t.ss_number_of_sprints / t.minutes * 90
    t["hsr90"] = t.ss_meters_covered_high_speed_running_km / t.minutes * 90
    t["spr_km90"] = t.ss_meters_covered_sprinting_km / t.minutes * 90 if "ss_meters_covered_sprinting_km" in t else np.nan
    t["carry90"] = t.ss_total_ball_carries_distance / t.minutes * 90
    t["pcar90"] = t.ss_progressive_carries / t.minutes * 90
    ui.kpi_row([
        ("Avg distance /90", f"{t.km90.mean():.1f} km", f"max {t.km90.max():.1f} km", True),
        ("Avg sprints /90", f"{t.sprints90.mean():.1f}", f"max {t.sprints90.max():.0f}"),
        ("High-speed running /90", f"{t.hsr90.mean():.2f} km", ""),
        ("Progressive carries /90", f"{t.pcar90.mean():.1f}", f"best {t.pcar90.max():.1f}"),
    ])
    st.write("")
    t1, t2, t3 = st.tabs(["🏃 Work rate", "⚽ Ball carriers", "🌍 Team physical output"])
    with t1:
        pos = st.multiselect("Position", ["FWD", "MID", "DEF", "GK"], default=["FWD", "MID", "DEF"], key="ph_pos")
        d = t[t.position_group.isin(pos)]
        a, b = st.columns(2)
        with a:
            fig = px.box(d, x="position_group", y="km90", color="position_group", points="all", hover_name="player_name")
            fig.update_layout(xaxis_title=None, yaxis_title="km per 90")
            ui.plot(viz.style(fig, height=400, title="Distance per 90 by position", legend=False), key="ph_box")
        with b:
            fig = px.scatter(d, x="km90", y="sprints90", color="position_group", hover_name="player_name", hover_data=["national_team"], size=np.sqrt(d.minutes))
            ui.plot(viz.style(fig, height=400, title="Distance vs sprints (per 90)"), key="ph_scatter")
        fig = px.scatter(d, x="km90", y="rating_avg", color="position_group", hover_name="player_name")
        ui.plot(viz.style(fig, height=380, title="Does running earn better ratings?"), key="ph_rating")
        cols = st.columns(3)
        for col, (ttl, c) in zip(cols, [("Most distance /90", "km90"), ("Most sprints /90", "sprints90"), ("Most high-speed running /90", "hsr90")]):
            with col:
                top = d.sort_values(c, ascending=False).head(10)[["player_name", "national_team", c]]
                top.columns = ["Player", "Team", ttl]
                st.markdown(f"**{ttl}**")
                st.dataframe(top.round(2), hide_index=True, width="stretch")
    with t2:
        d = t[t.position_group != "GK"]
        a, b = st.columns(2)
        with a:
            fig = px.scatter(d, x="carry90", y="pcar90", color="position_group", hover_name="player_name", hover_data=["national_team"], size=np.sqrt(d.minutes))
            fig.update_xaxes(title="Carry distance per 90"); fig.update_yaxes(title="Progressive carries per 90")
            ui.plot(viz.style(fig, height=430, title="Ball carriers"), key="ph_carry")
        with b:
            top = d.sort_values("pcar90", ascending=False).head(15)
            fig = go.Figure(go.Bar(y=(top.player_name + " (" + top.national_team + ")")[::-1], x=top.pcar90[::-1], orientation="h", marker_color=viz.TEAM_A))
            ui.plot(viz.style(fig, height=430, title="Top progressive carriers per 90", legend=False), key="ph_topcarry")
        st.markdown("**Dribble origins** – where successful dribbles start for the most prolific carriers")
        names = d.sort_values("pcar90", ascending=False).head(25).player_name.tolist()
        pn = st.selectbox("Player", names, key="ph_player")
        dr = ev[(ev.player_name == pn) & (ev.event_type == "dribble")]
        fig = viz.pitch(height=430, title=f"{pn} – dribbles ({len(dr)})")
        for ok, col, nm in ((True, viz.GREEN, "Successful"), (False, viz.RED, "Failed")):
            s = dr[dr.ok == ok]
            fig.add_trace(go.Scatter(x=viz.tx(s.x), y=viz.ty(s.y), mode="markers", name=f"{nm} ({len(s)})", marker=dict(size=11, color=col, line=dict(color="#0b1220", width=1)),
                                     text=[f"{int(r.minute)}' vs {r.opponent}" for r in s.itertuples()], hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="ph_dribbles")
    with t3:
        g = tm.groupby("team").agg(km=("ss_kilometers_covered", "mean"), sprints=("ss_number_of_sprints", "mean"), poss=("possession_pct", "mean"), xg=("xg", "mean"), M=("match_key", "nunique")).dropna().reset_index()
        a, b = st.columns(2)
        with a:
            fig = px.scatter(g, x="poss", y="km", text="team", color="sprints", color_continuous_scale="Sunset", size="M")
            fig.update_traces(textposition="top center", textfont_size=9)
            fig.update_xaxes(title="Possession %"); fig.update_yaxes(title="Team km per match")
            ui.plot(viz.style(fig, height=500, title="Without the ball you run more", legend=False), key="ph_team1")
        with b:
            top = g.sort_values("km", ascending=False).head(20)
            fig = go.Figure(go.Bar(y=top.team[::-1], x=top.km[::-1], orientation="h", marker_color=viz.TEAM_B))
            ui.plot(viz.style(fig, height=500, title="Team distance per match (top 20)", legend=False), key="ph_team2")
        st.dataframe(g.round(1).rename(columns={"team": "Team", "km": "km / match", "sprints": "Sprints / match", "poss": "Possession %", "xg": "xG / match"}).sort_values("km / match", ascending=False), hide_index=True, width="stretch", height=320)
