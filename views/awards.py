"""Awards & Team of the Tournament drawn on the pitch."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

# slot: (label, x, y, allowed primary positions); y low = right side
RB = ["Right Back", "Right Wing-Back"]; LB = ["Left Back", "Left Wing-Back"]; CB = ["Center Back"]
DM = ["Defensive Midfielder"]; CM = ["Central Midfielder", "Defensive Midfielder", "Attacking Midfielder"]
AM = ["Attacking Midfielder", "Central Midfielder"]; RW = ["Right Winger", "Right Midfielder"]; LW = ["Left Winger", "Left Midfielder"]
ST = ["Striker", "Forward"]; GK = ["Keeper"]
FORMATIONS = {
    "4-3-3": [("GK", 6, 50, GK), ("RB", 25, 85 - 70, RB), ("CB", 22, 38, CB), ("CB", 22, 62, CB), ("LB", 25, 85, LB), ("DM", 42, 50, DM),
              ("CM", 55, 30, CM), ("CM", 55, 70, CM), ("RW", 80, 18, RW), ("ST", 88, 50, ST), ("LW", 80, 82, LW)],
    "4-2-3-1": [("GK", 6, 50, GK), ("RB", 25, 15, RB), ("CB", 22, 38, CB), ("CB", 22, 62, CB), ("LB", 25, 85, LB), ("DM", 42, 38, DM + CM), ("DM", 42, 62, DM + CM),
                ("RW", 70, 18, RW), ("AM", 68, 50, AM), ("LW", 70, 82, LW), ("ST", 88, 50, ST)],
    "4-4-2": [("GK", 6, 50, GK), ("RB", 25, 15, RB), ("CB", 22, 38, CB), ("CB", 22, 62, CB), ("LB", 25, 85, LB), ("RM", 55, 15, RW + CM), ("CM", 50, 38, CM),
              ("CM", 50, 62, CM), ("LM", 55, 85, LW + CM), ("ST", 85, 38, ST), ("ST", 85, 62, ST)],
    "3-5-2": [("GK", 6, 50, GK), ("CB", 22, 25, CB), ("CB", 20, 50, CB), ("CB", 22, 75, CB), ("RWB", 52, 10, RB + RW), ("CM", 48, 35, CM), ("DM", 42, 50, DM),
              ("CM", 48, 65, CM), ("LWB", 52, 90, LB + LW), ("ST", 85, 38, ST), ("ST", 85, 62, ST)],
}


def _best_xi(totals: pd.DataFrame, formation: str, min_min: int) -> list[dict]:
    pool = totals[(totals.minutes >= min_min)].copy()
    pool["score"] = pool.rating_avg
    picked, out = set(), []
    slots = FORMATIONS[formation]
    # fill the scarcest roles first (GK, wide, striker) then the rest
    for label, x, y, allowed in sorted(slots, key=lambda s: len(s[3])):
        cand = pool[pool.primary_position.isin(allowed) & ~pool.player_key.isin(picked)]
        if cand.empty:
            grp = {"GK": "GK", "RB": "DEF", "CB": "DEF", "LB": "DEF", "RWB": "DEF", "LWB": "DEF", "DM": "MID", "CM": "MID", "AM": "MID", "RM": "MID", "LM": "MID"}.get(label, "FWD")
            cand = pool[(pool.position_group == grp) & ~pool.player_key.isin(picked)]
        if cand.empty:
            continue
        r = cand.sort_values("score", ascending=False).iloc[0]
        picked.add(r.player_key)
        out.append(dict(slot=label, x=x, y=y, name=r.player_name, team=r.national_team, rating=r.rating_avg, goals=r.goals, assists=r.assists, minutes=r.minutes, pos=r.primary_position))
    return out


def render(data):
    totals, players, pm = data["totals"], data["players"], data["pm"]
    t = totals.merge(players[["player_key", "primary_position", "age_at_tournament_start", "market_value_eur"]], on="player_key", how="left")
    st.title("🏅 Awards & Team of the Tournament")
    c1, c2 = st.columns([1, 2])
    min_min = c1.slider("Minimum minutes", 90, 600, 270, 30, key="aw_min")
    # ---- award cards -----------------------------------------------------------
    boot = t.sort_values(["goals", "assists", "minutes"], ascending=[False, False, True]).iloc[0]
    ball = t[t.minutes >= min_min].sort_values("rating_avg", ascending=False).iloc[0]
    gk = t[(t.position_group == "GK") & (t.minutes >= min_min)].sort_values("fm_goals_prevented", ascending=False).iloc[0]
    young = t[(t.age_at_tournament_start <= 21) & (t.minutes >= min_min)].sort_values("rating_avg", ascending=False)
    pm_ = t.sort_values(["assists", "xa"], ascending=False).iloc[0]
    xt = t[t.minutes >= min_min].sort_values("xt_per90", ascending=False).iloc[0]
    ui.kpi_row([
        ("🥇 Golden Boot", boot.player_name, f"{boot.national_team} · {int(boot.goals)} goals · {int(boot.assists)} assists", True),
        ("⭐ Best player (rating)", ball.player_name, f"{ball.national_team} · {ball.rating_avg:.2f} avg rating"),
        ("🧤 Golden Glove", gk.player_name, f"{gk.national_team} · {gk.fm_goals_prevented:+.1f} goals prevented"),
        ("🌱 Young player (≤ 21)", young.iloc[0].player_name if len(young) else "–", f"{young.iloc[0].national_team} · {young.iloc[0].rating_avg:.2f}" if len(young) else ""),
        ("🎯 Top creator", pm_.player_name, f"{pm_.national_team} · {int(pm_.assists)} assists · xA {pm_.xa:.1f}"),
        ("🔥 Most threat /90", xt.player_name, f"{xt.national_team} · xT {xt.xt_per90:.2f}/90"),
    ])
    st.write("")
    t1, t2, t3 = st.tabs(["⭐ Team of the Tournament", "🏆 Leaderboards", "🔁 Super-subs"])
    with t1:
        form = st.radio("Formation", list(FORMATIONS), horizontal=True, key="aw_form")
        xi = _best_xi(t, form, min_min)
        fig = viz.pitch(height=640, title=f"Team of the Tournament · {form} (ranked by average rating, ≥ {min_min} min)")
        for p in xi:
            fig.add_trace(go.Scatter(x=[viz.tx(p["x"])], y=[viz.ty(p["y"])], mode="markers+text", showlegend=False,
                                     marker=dict(size=34, color=viz.GOLD if p["rating"] >= 7.8 else viz.TEAM_A, line=dict(color="#0b1220", width=2)),
                                     text=[f"{p['rating']:.1f}"], textfont=dict(size=11, color="#0b1220"), textposition="middle center",
                                     hovertemplate=f"<b>{p['name']}</b> ({p['team']})<br>{p['pos']}<br>{int(p['minutes'])} min · {int(p['goals'])}G {int(p['assists'])}A<extra></extra>"))
            fig.add_annotation(x=viz.tx(p["x"]), y=viz.ty(p["y"]) - 5.3, text=f"<b>{viz.short_name(p['name'])}</b><br><span style='font-size:10px;color:#9fb3c8'>{p['team']}</span>",
                               showarrow=False, font=dict(size=12, color="#fff"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="aw_xi")
        st.dataframe(pd.DataFrame(xi)[["slot", "name", "team", "pos", "rating", "minutes", "goals", "assists"]].rename(columns={"slot": "Slot", "name": "Player", "team": "Team", "pos": "Position", "rating": "Rating", "minutes": "Min", "goals": "G", "assists": "A"}).round(2), hide_index=True, width="stretch")
    with t2:
        metric = st.selectbox("Leaderboard", ["Goals", "Assists", "Goals + assists", "xG", "xA", "xT added", "Shots", "Key passes", "Tackles", "Interceptions", "Rating (avg)", "Distance (km)", "Sprints"], key="aw_metric")
        col = {"Goals": "goals", "Assists": "assists", "xG": "xg", "xA": "xa", "xT added": "xt", "Shots": "shots", "Key passes": "ss_key_passes", "Tackles": "fm_tackles",
               "Interceptions": "fm_interceptions", "Rating (avg)": "rating_avg", "Distance (km)": "ss_kilometers_covered", "Sprints": "ss_number_of_sprints"}.get(metric)
        d = t.copy()
        if metric == "Goals + assists":
            d["v"] = d.goals + d.assists
        else:
            d["v"] = d[col]
        d = d[d.minutes >= (min_min if metric == "Rating (avg)" else 1)]
        top = d.sort_values("v", ascending=False).head(20)
        fig = go.Figure(go.Bar(y=(top.player_name + " (" + top.national_team + ")")[::-1], x=top.v[::-1], orientation="h", marker_color=viz.GOLD))
        ui.plot(viz.style(fig, height=560, title=f"Top 20 – {metric}", legend=False), key="aw_lb")
    with t3:
        bench = pm[~pm.is_starter & (pm.minutes > 0)].groupby(["player_key", "player_name", "team"]).agg(Apps=("match_key", "nunique"), Min=("minutes", "sum"), Goals=("goals", "sum"), Assists=("assists", "sum"), xG=("xg", "sum"), xA=("xa", "sum")).reset_index()
        bench["G+A"] = bench.Goals + bench.Assists
        bench["G+A /90"] = (bench["G+A"] / bench.Min * 90).round(2)
        st.markdown("**Impact off the bench** – goals and assists scored as a substitute")
        st.dataframe(bench.sort_values(["G+A", "xG"], ascending=False).head(15).drop(columns="player_key").round(2).rename(columns={"player_name": "Player", "team": "Team"}), hide_index=True, width="stretch")
