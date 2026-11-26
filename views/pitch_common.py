"""Shared scope / filter widgets for the pitch atlas pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

PERIODS = {"All": None, "1st half": [1], "2nd half": [2], "Extra time": [3, 4]}


def scope(data, key: str, allow=("Whole tournament", "Team", "Player", "Match"), default_team="Spain", filters: bool = True):
    """Returns (events_df, label, meta). Events are in-play (no shoot-out) in each team's own attacking frame."""
    ev, m = data["ev"], data["matches"]
    e = ev[ev.period_ord < 5]
    c = st.columns([1.1, 1.3, 1.8, 1.8])
    level = c[0].selectbox("Scope", list(allow), key=f"{key}_lvl")
    team = player = mk = None
    label = "Whole tournament"
    if level in ("Team", "Player"):
        teams = sorted(e.team.unique())
        team = c[1].selectbox("Team", teams, index=teams.index(default_team) if default_team in teams else 0, key=f"{key}_team")
        e = e[e.team == team]
        label = team
    if level == "Player":
        names = e.player_name.dropna().value_counts().index.tolist()
        player = c[2].selectbox("Player", names, key=f"{key}_player")
        e = e[e.player_name == player]
        label = f"{player} ({team})"
        mats = ["All matches"] + sorted(e.match_key.unique())
        pick = c[3].selectbox("Matches", mats, key=f"{key}_pm")
        if pick != "All matches":
            mk = pick
            e = e[e.match_key == mk]
            label += f" · {mk}"
    elif level == "Team":
        mats = ["All matches"] + sorted(e.match_key.unique())
        pick = c[2].selectbox("Matches", mats, key=f"{key}_tm")
        if pick != "All matches":
            mk = pick
            e = e[e.match_key == mk]
            label += f" · {mk}"
    elif level == "Match":
        labels = m.sort_values("kickoff_utc").label.tolist()
        lab = c[1].selectbox("Match", labels, index=len(labels) - 1, key=f"{key}_match")
        r = m[m.label == lab].iloc[0]
        mk = r.match_key
        team = c[2].selectbox("Team", [r.home_team, r.away_team], key=f"{key}_mteam")
        e = e[(e.match_key == mk) & (e.team == team)]
        label = f"{team} · {mk}"
    if filters:
        with st.expander("More filters – period, minutes, game state"):
            f1, f2, f3 = st.columns(3)
            per = f1.selectbox("Period", list(PERIODS), key=f"{key}_per")
            mins = f2.slider("Minutes", 0, 120, (0, 120), key=f"{key}_min")
            states = f3.multiselect("Game state", ["Leading", "Level", "Trailing"], default=["Leading", "Level", "Trailing"], key=f"{key}_state")
        if PERIODS[per]:
            e = e[e.period_ord.isin(PERIODS[per])]
        e = e[(e.minute >= mins[0]) & (e.minute <= mins[1]) & e.state.isin(states)]
    return e, label, dict(level=level, team=team, player=player, match=mk)
