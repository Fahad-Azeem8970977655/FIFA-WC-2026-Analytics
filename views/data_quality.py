"""Data quality & provider agreement."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    m, ev, shots, pm, goals, totals, heat = data["matches"], data["ev"], data["shots"], data["pm"], data["goals"], data["totals"], data["heat"]
    st.title("🧪 Data Quality & Provider Agreement")
    st.caption("How complete and consistent the data behind the dashboard is.")
    g = shots[shots.is_goal & ~shots.is_shootout].groupby(["match_key", "scorer_team"]).size()
    bad = 0
    for r in m.itertuples():
        if g.get((r.match_key, r.home_team), 0) != r.home_goals or g.get((r.match_key, r.away_team), 0) != r.away_goals:
            bad += 1
    per = ev.groupby("match_key").size()
    linked = int(goals.ev_idx.notna().sum())
    ui.kpi_row([("Matches with events", f"{ev.match_key.nunique()} / {len(m)}", f"{per.min():,}–{per.max():,} events each", True), ("Scorelines matching shot data", f"{len(m) - bad} / {len(m)}", "own goals credited to the beneficiary"),
                ("Goals linked to a build-up", f"{linked} / {len(goals)}", f"{linked / len(goals) * 100:.0f}%"), ("Shots linked to events", f"{int(ev.xg.notna().sum()):,}", f"of {int((shots.is_shootout == False).sum()):,} shots"),
                ("Players with minutes but no heat", int(((totals.minutes > 0) & ~totals.player_key.isin(heat.player_key)).sum()), "")])
    st.write("")
    t1, t2, t3 = st.tabs(["✅ Completeness", "⚖️ Provider ratings", "🔍 Match-level checks"])
    with t1:
        cols = ["x", "y", "end_x", "end_y", "player_name", "outcome"] if "outcome" in ev else ["x", "y", "end_x", "end_y", "player_name"]
        miss = ev[[c for c in cols if c in ev]].isna().mean().mul(100).round(1).reset_index()
        miss.columns = ["Field", "Missing %"]
        a, b = st.columns(2)
        with a:
            fig = px.bar(miss, x="Field", y="Missing %", color_discrete_sequence=[viz.GOLD])
            ui.plot(viz.style(fig, height=320, title="Missing values in the event table (end_x/y are only for passes)", legend=False), key="dq_miss")
        with b:
            ec = ev.event_type.value_counts().reset_index()
            ec.columns = ["Event type", "Rows"]
            st.dataframe(ec, hide_index=True, width="stretch", height=320)
        c = pd.DataFrame({"Table": ["Matches", "Players", "Player totals", "Player × match", "Team × match", "Shots", "Events", "Heat points", "Sequences", "Corners", "Transitions"],
                          "Rows": [len(m), len(data["players"]), len(totals), len(pm), len(data["tm"]), len(shots), len(ev), len(heat), len(data["seqs"]), len(data["corners"]), len(data["trans"])]})
        st.dataframe(c, hide_index=True, width="stretch")
    with t2:
        r = pm[["rating_fotmob", "rating_sofascore"]].dropna() if {"rating_fotmob", "rating_sofascore"} <= set(pm.columns) else pd.DataFrame()
        if r.empty:
            st.info("Both provider ratings are not available in this dataset.")
        else:
            corr = r.corr().iloc[0, 1]
            ui.kpi_row([("Matched ratings", f"{len(r):,}", "player-matches with both", True), ("Correlation", f"{corr:.2f}", "FotMob vs SofaScore"), ("Mean abs. difference", f"{(r.rating_fotmob - r.rating_sofascore).abs().mean():.2f}", ""),
                        ("FotMob higher on average by", f"{(r.rating_fotmob - r.rating_sofascore).mean():+.2f}", "")])
            fig = px.scatter(r.sample(min(len(r), 3000), random_state=1), x="rating_fotmob", y="rating_sofascore", opacity=0.4, color_discrete_sequence=[viz.TEAM_A])
            fig.add_shape(type="line", x0=4, y0=4, x1=10, y1=10, line=dict(color=viz.ref(), dash="dash"))
            ui.plot(viz.style(fig, height=420, title="Provider ratings per player-match", legend=False), key="dq_rate")
            d = pm.dropna(subset=["rating_fotmob", "rating_sofascore"]).assign(diff=lambda x: x.rating_fotmob - x.rating_sofascore)
            big = d.reindex(d["diff"].abs().sort_values(ascending=False).index).head(12)[["match_key", "player_name", "team", "rating_fotmob", "rating_sofascore", "diff"]]
            st.markdown("**Biggest disagreements**")
            st.dataframe(big.round(2), hide_index=True, width="stretch")
    with t3:
        x = ev.groupby("match_key").agg(Events=("event_type", "size"), Passes=("event_type", lambda s: (s == "pass").sum()), Shot_events=("event_type", lambda s: (s == "shot").sum())).reset_index()
        sh = shots[~shots.is_shootout].groupby("match_key").size().rename("Shots_table")
        x = x.merge(sh, on="match_key", how="left")
        x["Shot gap"] = x.Shots_table - x.Shot_events
        x = x.merge(m[["match_key", "label"]], on="match_key")
        fig = px.histogram(x, x="Events", nbins=30, color_discrete_sequence=[viz.TEAM_A])
        ui.plot(viz.style(fig, height=280, title="Events per match", legend=False), key="dq_hist")
        st.markdown("**Matches with the largest gap between provider shot table and shot events** (a gap means a few shots could not be linked)")
        st.dataframe(x.reindex(x["Shot gap"].abs().sort_values(ascending=False).index).head(15)[["match_key", "label", "Events", "Shot_events", "Shots_table", "Shot gap"]], hide_index=True, width="stretch")
        st.download_button("⬇️ Download match checks (CSV)", x.to_csv(index=False).encode(), "wc2026_data_checks.csv", "text/csv")
