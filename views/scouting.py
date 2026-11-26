"""Scouting: role-based ranking, player similarity map, goalkeeper analysis, CSV export."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

FEATURES = {  # label -> (column, per90?)
    "Goals": ("goals", True), "xG": ("xg", True), "Shots": ("shots", True), "xA": ("xa", True), "Assists": ("assists", True),
    "Chances created": ("fm_chances_created", True), "Dribbles won": ("fm_successful_dribbles", True),
    "Box touches": ("fm_touches_in_opposition_box", True), "Final-third passes": ("fm_passes_into_final_third", True),
    "Passes completed": ("passes_completed", True), "Pass accuracy %": ("pass_accuracy_pct", False), "xT": ("xt", True),
    "Tackles": ("fm_tackles", True), "Interceptions": ("fm_interceptions", True), "Clearances": ("fm_clearances", True),
    "Recoveries": ("fm_recoveries", True), "Aerials won": ("fm_aerial_duels_won", True), "Touches": ("touches", True),
}
ROLES = {
    "Finisher": ["Goals", "xG", "Shots", "Box touches"],
    "Creator": ["xA", "Chances created", "xT", "Final-third passes", "Assists"],
    "Progressor / dribbler": ["xT", "Dribbles won", "Final-third passes", "Box touches"],
    "Ball winner": ["Tackles", "Interceptions", "Recoveries"],
    "Defensive wall": ["Clearances", "Aerials won", "Interceptions", "Tackles"],
    "Playmaker (build-up)": ["Passes completed", "Pass accuracy %", "xT", "Touches"],
}


@st.cache_data(show_spinner=False)
def feature_frame(totals: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    f = totals[["player_key", "player_name", "national_team", "position_group", "minutes", "club", "rating_avg", "goals", "assists"]].copy()
    for lbl, (col, per90) in FEATURES.items():
        v = totals[col].fillna(0)
        f[lbl] = v / totals.minutes.replace(0, np.nan) * 90 if per90 else totals[col]
    f = f.merge(players[["player_key", "age_at_tournament_start", "market_value_eur", "primary_position"]], on="player_key", how="left")
    return f


def render(data):
    totals, players = data["totals"], data["players"]
    st.title("🔍 Scouting Hub")
    f = feature_frame(totals, players)
    t1, t2, t3 = st.tabs(["🏅 Role rankings", "🧬 Similar players", "🧤 Goalkeepers"])

    with t1:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.4, 1.6])
            pos = c1.multiselect("Position", ["FWD", "MID", "DEF"], default=["FWD", "MID"], key="sc_pos")
            role = c2.selectbox("Role profile", list(ROLES), key="sc_role")
            minutes = c3.slider("Min. minutes", 90, 700, 270, 30, key="sc_min")
            age = c4.slider("Age", 16, 42, (16, 42), key="sc_age")
            teams = st.multiselect("Teams (empty = all)", sorted(f.national_team.unique()), key="sc_teams")
        d = f[f.position_group.isin(pos) & (f.minutes >= minutes) & f.age_at_tournament_start.between(*age)].copy()
        pool = f[f.position_group.isin(pos) & (f.minutes >= minutes)]
        if teams:
            d = d[d.national_team.isin(teams)]
        if d.empty:
            st.warning("No players match.")
            return
        feats = ROLES[role]
        for k in feats:
            d[k + " pct"] = d[k].apply(lambda v: (pool[k] < v).mean() * 100)
        d["Role score"] = d[[k + " pct" for k in feats]].mean(axis=1).round(0)
        d = d.sort_values("Role score", ascending=False)
        st.caption(f"Role score = average percentile of {', '.join(feats)} versus the filtered pool.")
        show = d.head(40)[["player_name", "national_team", "position_group", "club", "age_at_tournament_start", "minutes", "Role score"] + feats].copy()
        show.insert(5, "Value €M", (d.head(40).market_value_eur / 1e6).round(1))
        show = show.rename(columns={"player_name": "Player", "national_team": "Team", "position_group": "Pos", "club": "Club", "age_at_tournament_start": "Age", "minutes": "Min"})
        st.dataframe(show.round(2), hide_index=True, width="stretch", height=520,
                     column_config={"Role score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")})
        st.download_button("⬇️ Download ranking (CSV)", d.round(3).to_csv(index=False).encode(), "wc2026_scouting.csv", "text/csv")
        x, y = st.columns(2)
        sel = x.selectbox("Scatter X", list(FEATURES), index=list(FEATURES).index(feats[0]), key="sc_x")
        sel2 = y.selectbox("Scatter Y", list(FEATURES), index=list(FEATURES).index(feats[1] if len(feats) > 1 else feats[0]), key="sc_y")
        fig = px.scatter(d, x=sel, y=sel2, color="Role score", hover_name="player_name", hover_data=["national_team", "minutes"],
                         color_continuous_scale="Tealgrn", size=np.sqrt(d.minutes))
        ui.plot(viz.style(fig, height=470, title=f"{sel2} vs {sel} (per 90)", legend=False), key="sc_scatter")

    with t2:
        c1, c2, c3 = st.columns([1, 1.6, 1])
        pos_g = c1.selectbox("Position group", ["FWD", "MID", "DEF"], index=0, key="sim_pos")
        pool = f[(f.position_group == pos_g) & (f.minutes >= 180)].reset_index(drop=True)
        name = c2.selectbox("Player", pool.sort_values("minutes", ascending=False).player_name + " (" + pool.sort_values("minutes", ascending=False).national_team + ")", key="sim_player")
        n = c3.slider("Similar players", 3, 15, 8, key="sim_n")
        cols = list(FEATURES)
        X = pool[cols].fillna(0).to_numpy(float)
        Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        pname = name.rsplit(" (", 1)[0]
        i = pool.index[pool.player_name == pname][0]
        zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
        sim = zn @ zn[i]
        order = np.argsort(-sim)
        top = [j for j in order if j != i][:n]
        res = pool.loc[top, ["player_name", "national_team", "club", "minutes", "rating_avg"]].copy()
        res.insert(0, "Similarity %", np.round(sim[top] * 100, 0))
        res.columns = ["Similarity %", "Player", "Team", "Club", "Min", "Avg rating"]
        a, b = st.columns([1, 1.4])
        with a:
            st.dataframe(res.round(2), hide_index=True, width="stretch", height=420,
                         column_config={"Similarity %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})
        with b:
            U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
            pc = Z @ Vt[:2].T
            fig = go.Figure(go.Scatter(x=pc[:, 0], y=pc[:, 1], mode="markers", marker=dict(size=7, color="#475569", opacity=0.6), text=pool.player_name, hovertemplate="%{text}<extra></extra>", name="Pool"))
            fig.add_trace(go.Scatter(x=pc[top, 0], y=pc[top, 1], mode="markers+text", text=pool.loc[top, "player_name"].map(viz.short_name), textposition="top center",
                                     marker=dict(size=11, color=viz.GOLD), name="Most similar"))
            fig.add_trace(go.Scatter(x=[pc[i, 0]], y=[pc[i, 1]], mode="markers+text", text=[viz.short_name(pname)], textposition="top center",
                                     marker=dict(size=16, color=viz.TEAM_A, symbol="star", line=dict(color="#fff", width=1)), name=pname))
            fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
            ui.plot(viz.style(fig, height=420, title="Player map (PCA of per-90 profile)"), key="sim_map")

    with t3:
        gk = totals[(totals.position_group == "GK") & (totals.minutes >= 90)].copy()
        gk["xGOT faced"] = gk.fm_xgot_faced
        gk["Goals conceded"] = gk.fm_goals_conceded
        gk["Goals prevented"] = gk.fm_goals_prevented
        gk["Saves"] = gk.saves
        gk = gk.sort_values("Goals prevented", ascending=False)
        fig = px.bar(gk.head(15), x="Goals prevented", y="player_name", orientation="h", color="Goals prevented", color_continuous_scale=["#f87171", "#334155", "#22d3a6"], color_continuous_midpoint=0,
                     hover_data=["national_team", "xGOT faced", "Goals conceded"])
        fig.update_yaxes(autorange="reversed", title=None)
        ui.plot(viz.style(fig, height=480, title="Goals prevented (xGOT faced − goals conceded)", legend=False), key="gk_bar")
        out = gk[["player_name", "national_team", "minutes", "Saves", "xGOT faced", "Goals conceded", "Goals prevented", "pass_accuracy_pct", "rating_avg"]]
        out.columns = ["Keeper", "Team", "Min", "Saves", "xGOT faced", "Conceded", "Prevented", "Pass acc %", "Avg rating"]
        st.dataframe(out.round(2), hide_index=True, width="stretch")
