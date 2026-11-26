"""Head-to-head comparison for teams and players."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import ui, viz
from views.player import _percentiles

TEAM_METRICS = [  # label, column, higher_is_better
    ("xG / match", "xg", True), ("xG against / match", "xga", False), ("Possession %", "possession_pct", True), ("Shots / match", "total_shots", True),
    ("Pass accuracy %", "pass_acc", True), ("Field tilt %", "field_tilt", True), ("PPDA (press)", "ppda", False), ("High turnovers", "high_turnovers", True),
    ("xT created", "xt", True), ("Progressive passes", "prog_passes", True), ("Box entries", "box_entries", True), ("Forward pass %", "fwd_share", True),
]


@st.cache_data(show_spinner=False)
def team_table(tm: pd.DataFrame, tact: pd.DataFrame) -> pd.DataFrame:
    opp = tm[["match_key", "team", "xg"]].rename(columns={"team": "opp", "xg": "xga"})
    t = tm.merge(opp, left_on=["match_key", "opponent"], right_on=["match_key", "opp"])
    a = t.groupby("team").agg(xg=("xg", "mean"), xga=("xga", "mean"), possession_pct=("possession_pct", "mean"), total_shots=("total_shots", "mean"),
                              acc=("fm_accurate_passes", "sum"), ps=("fm_passes", "sum"), goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"))
    a["pass_acc"] = a.acc / a.ps * 100
    b = tact.groupby("team")[["field_tilt", "ppda", "high_turnovers", "xt", "prog_passes", "box_entries", "fwd_share"]].mean()
    return a.join(b).drop(columns=["acc", "ps"])


def render(data):
    st.title("⚖️ Head-to-Head")
    mode = st.radio("Compare", ["Teams", "Players"], horizontal=True, key="cp_mode")
    if mode == "Teams":
        tt = team_table(data["tm"], data["tact"])
        teams = sorted(tt.index)
        c1, c2 = st.columns(2)
        a = c1.selectbox("Team A", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="cp_a")
        b = c2.selectbox("Team B", teams, index=teams.index("Argentina") if "Argentina" in teams else 1, key="cp_b")
        labels, va, vb, rows = [], [], [], []
        for lbl, col, hib in TEAM_METRICS:
            pct = tt[col].rank(pct=True) * 100
            if not hib:
                pct = 100 - pct + 100 / len(tt)
            labels.append(lbl)
            va.append(round(float(pct[a]), 0)); vb.append(round(float(pct[b]), 0))
            rows.append((lbl, tt.loc[a, col], tt.loc[b, col]))
        c1, c2 = st.columns([1.1, 1])
        with c1:
            ui.plot(viz.radar(labels, va, a, viz.TEAM_A, compare=(b, vb), height=460), key="cp_radar_t")
            st.caption("Percentile rank among all 48 teams (PPDA and xG against are inverted so outward = better).")
        with c2:
            ui.plot(viz.stat_bars([(r[0], float(r[1]), float(r[2])) for r in rows], a, b), key="cp_bars_t")
        h2h = data["matches"]
        h2h = h2h[((h2h.home_team == a) & (h2h.away_team == b)) | ((h2h.home_team == b) & (h2h.away_team == a))]
        if len(h2h):
            st.markdown("**Played each other at this World Cup**")
            st.dataframe(h2h[["match_key", "stage", "home_team", "home_goals", "away_goals", "away_team"]], hide_index=True, width="stretch")
    else:
        totals = data["totals"]
        c1, c2, c3 = st.columns([1, 1.6, 1.6])
        pos = c1.selectbox("Position group", ["FWD", "MID", "DEF", "GK"], key="cp_pos")
        pool = totals[(totals.position_group == pos) & (totals.minutes >= 90)].sort_values("minutes", ascending=False)
        lab = {r.player_key: f"{r.player_name} ({r.national_team})" for r in pool.itertuples()}
        keys = list(lab)
        ka = c2.selectbox("Player A", keys, format_func=lab.get, key="cp_pa")
        kb = c3.selectbox("Player B", keys, index=min(1, len(keys) - 1), format_func=lab.get, key="cp_pb")
        ra, rb = pool[pool.player_key == ka].iloc[0], pool[pool.player_key == kb].iloc[0]
        la, pa = _percentiles(totals, ra, pos)
        _, pb = _percentiles(totals, rb, pos)
        c1, c2 = st.columns([1.1, 1])
        with c1:
            ui.plot(viz.radar(la, pa, ra.player_name, viz.TEAM_A, compare=(rb.player_name, pb), height=460), key="cp_radar_p")
        with c2:
            spec = [("Minutes", "minutes"), ("Goals", "goals"), ("Assists", "assists"), ("xG", "xg"), ("xA", "xa"), ("xT", "xt"), ("Shots", "shots"), ("Passes completed", "passes_completed"),
                    ("Touches", "touches"), ("Avg rating", "rating_avg")]
            rows = [(l, float(ra[c] or 0), float(rb[c] or 0)) for l, c in spec if c in totals.columns]
            ui.plot(viz.stat_bars(rows, ra.player_name, rb.player_name), key="cp_bars_p")
