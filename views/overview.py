"""Tournament overview: standings, results, scoring leaders, team attack/defence profile."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.data import STAGE_ORDER


def _standings(matches: pd.DataFrame) -> pd.DataFrame:
    g = matches[matches.stage.astype(str) == "Group Stage"]
    rows = []
    for r in g.itertuples():
        for team, gf, ga in ((r.home_team, r.home_goals, r.away_goals), (r.away_team, r.away_goals, r.home_goals)):
            rows.append(dict(Group=r.group, Team=team, P=1, W=int(gf > ga), D=int(gf == ga), L=int(gf < ga), GF=gf, GA=ga, Pts=3 * int(gf > ga) + int(gf == ga)))
    d = pd.DataFrame(rows).groupby(["Group", "Team"], as_index=False).sum()
    d["GD"] = d.GF - d.GA
    d = d.sort_values(["Group", "Pts", "GD", "GF"], ascending=[True, False, False, False])
    d["Pos"] = d.groupby("Group").cumcount() + 1
    return d[["Group", "Pos", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]]


def render(data):
    m, shots, tm, totals = data["matches"], data["shots"], data["tm"], data["totals"]
    st.title("🏆 FIFA World Cup 2026 – Tournament Overview")
    final = m[m.stage.astype(str) == "Final"].iloc[0]
    third = m[m.stage.astype(str) == "Third Place"].iloc[0]
    sh = shots[~shots.is_shootout]
    ui.kpi_row([
        ("Champion", final.winner, f"Final: {final.home_team} {int(final.home_goals)}–{int(final.away_goals)} {final.away_team}", True),
        ("Matches", len(m), f"{int(m.went_to_penalties.sum())} decided on penalties"),
        ("Goals", int(m.total_goals.sum()), f"{m.total_goals.mean():.2f} per match"),
        ("Shots / xG", f"{len(sh):,}", f"xG {sh.xg.sum():.0f} · {sh.is_goal.mean() * 100:.1f}% conversion"),
        ("Avg shot distance", f"{sh.distance_m.mean():.1f} m", f"goals avg {sh[sh.is_goal].distance_m.mean():.1f} m"),
        ("Pass sequences", f"{len(data['seqs']):,}", f"{int(data['seqs'].shot_goal.sum())} ended in goals"),
    ])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["📊 Standings & Results", "⚽ Scoring Leaders", "🛡️ Team Profiles", "🧭 Where goals come from"])

    with t1:
        st.markdown("#### Group tables")
        stand = _standings(m)
        groups = sorted(stand.Group.unique())
        cols = st.columns(2)
        for i, g in enumerate(groups):
            with cols[i % 2]:
                st.markdown(f"**Group {g}**")
                d = stand[stand.Group == g].drop(columns="Group")
                st.dataframe(d, hide_index=True, width="stretch",
                             column_config={"Pos": st.column_config.NumberColumn(width="small")}, height=178)
        st.markdown("#### Knockout results")
        ko = m[m.is_knockout].sort_values(["stage", "kickoff_utc"])
        ko = ko.assign(Score=ko.apply(lambda r: f"{int(r.home_goals)}–{int(r.away_goals)}" + (f" ({int(r.home_pens)}–{int(r.away_pens)} p)" if r.went_to_penalties else ""), axis=1))
        st.dataframe(ko[["match_key", "stage", "date", "home_team", "Score", "away_team", "winner"]].rename(columns={
            "match_key": "Match", "stage": "Stage", "date": "Date", "home_team": "Home", "away_team": "Away", "winner": "Winner"}),
            hide_index=True, width="stretch", height=420)

    with t2:
        c1, c2 = st.columns(2)
        pt = totals.sort_values(["goals", "assists"], ascending=False).head(15)
        with c1:
            fig = go.Figure()
            fig.add_bar(y=pt.player_name[::-1] + " (" + pt.national_team[::-1] + ")", x=pt.goals[::-1], orientation="h", name="Goals", marker_color=viz.GOLD)
            fig.add_bar(y=pt.player_name[::-1] + " (" + pt.national_team[::-1] + ")", x=pt.xg[::-1], orientation="h", name="xG", marker_color=viz.TEAM_A)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=520, title="Golden Boot race – goals vs xG"), key="ov_boot")
        with c2:
            pa = totals.sort_values(["assists", "xa"], ascending=False).head(15)
            fig = go.Figure()
            fig.add_bar(y=pa.player_name[::-1] + " (" + pa.national_team[::-1] + ")", x=pa.assists[::-1], orientation="h", name="Assists", marker_color=viz.GREEN)
            fig.add_bar(y=pa.player_name[::-1] + " (" + pa.national_team[::-1] + ")", x=pa.xa[::-1], orientation="h", name="xA", marker_color=viz.PURPLE)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=520, title="Playmakers – assists vs xA"), key="ov_ast")
        rated = totals[totals.minutes >= 270].sort_values("rating_avg", ascending=False).head(12)[["player_name", "national_team", "position_group", "minutes", "goals", "assists", "rating_avg"]]
        rated.columns = ["Player", "Team", "Pos", "Min", "G", "A", "Avg rating"]
        st.markdown("#### Highest-rated players (≥ 270 min)")
        st.dataframe(rated, hide_index=True, width="stretch",
                     column_config={"Avg rating": st.column_config.ProgressColumn(min_value=6, max_value=10, format="%.2f")})

    with t3:
        agg = tm.groupby("team").agg(M=("match_key", "nunique"), GF=("goals_for", "sum"), GA=("goals_against", "sum"), xG=("xg", "sum"),
                                     Poss=("possession_pct", "mean"), Shots=("total_shots", "sum"), SoT=("shots_on_target", "sum"),
                                     Passes=("fm_passes", "sum"), Acc=("fm_accurate_passes", "sum")).reset_index()
        opp = tm[["match_key", "team", "xg"]].rename(columns={"team": "opp", "xg": "xGA"})
        tmo = tm.merge(opp, left_on=["match_key", "opponent"], right_on=["match_key", "opp"])
        xga = tmo.groupby("team").xGA.sum()
        agg["xGA"] = agg.team.map(xga)
        agg["xG/90"] = agg.xG / agg.M
        agg["xGA/90"] = agg.xGA / agg.M
        agg["Pass acc %"] = agg.Acc / agg.Passes * 100
        fig = px.scatter(agg, x="xG/90", y="xGA/90", size="M", text="team", color="Poss", color_continuous_scale="Tealgrn", hover_data=["GF", "GA"])
        fig.update_yaxes(autorange="reversed", title="xG conceded per match (better ↑)")
        fig.update_xaxes(title="xG created per match (better →)")
        fig.update_traces(textposition="top center", textfont_size=9)
        ui.plot(viz.style(fig, height=560, title="Attack vs defence profile (colour = avg possession %)", legend=False), key="ov_profile")
        show = agg[["team", "M", "GF", "GA", "xG", "xGA", "Poss", "Shots", "SoT", "Pass acc %"]].round(1).sort_values("xG", ascending=False)
        show.columns = ["Team", "M", "GF", "GA", "xG", "xGA", "Poss %", "Shots", "SoT", "Pass acc %"]
        st.dataframe(show, hide_index=True, width="stretch", height=420)

    with t4:
        c1, c2 = st.columns([2, 1])
        gl = shots[shots.is_goal & ~shots.is_shootout & ~shots.isowngoal]
        with c1:
            fig = viz.pitch(height=520, half=True)
            viz.add_heat(fig, gl.x_opta, gl.y_opta, sigma=1.6, bins=(30, 20))
            viz.add_shot_layer(fig, gl, lines=False)
            viz.attack_arrow(fig)
            ui.plot(fig, key="ov_goalmap")
            st.caption("Every in-play goal of the tournament (own goals & shoot-outs excluded). Head to Goal Analysis for filters, flows and build-ups.")
        with c2:
            ui.plot(viz.goalmouth_zone_grid(shots[~shots.is_shootout], title="Where goals hit the net", height=300), key="ov_grid")
            pc = shots[shots.is_goal & ~shots.is_shootout].pattern.value_counts().reset_index()
            pc.columns = ["Pattern", "Goals"]
            fig = px.pie(pc, names="Pattern", values="Goals", hole=0.55, color_discrete_sequence=[viz.TEAM_A, viz.TEAM_B, viz.GREEN, viz.GOLD, viz.PINK])
            ui.plot(viz.style(fig, height=260, title="Goal patterns", legend=False), key="ov_pie")
