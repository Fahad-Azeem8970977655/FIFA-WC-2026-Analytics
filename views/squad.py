"""Squad intelligence: age, height, market value, clubs, experience."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    pl, totals, tm = data["players"], data["totals"], data["tm"]
    st.title("🌍 Squad Intelligence")
    p = pl.merge(totals[["player_key", "minutes", "goals", "assists", "rating_avg", "xt"]], on="player_key", how="left")
    p["minutes"] = p.minutes.fillna(0)
    ui.kpi_row([
        ("Players", len(p), f"{p.national_team.nunique()} squads", True),
        ("Avg age", f"{p.age_at_tournament_start.mean():.1f}", f"{p.age_at_tournament_start.min():.0f}–{p.age_at_tournament_start.max():.0f}"),
        ("Avg height", f"{p.height_cm.mean():.0f} cm", ""),
        ("Total squad value", f"€{p.market_value_eur.sum() / 1e9:.1f}bn", f"avg €{p.market_value_eur.mean() / 1e6:.1f}M"),
        ("Clubs represented", p.club.nunique(), "domestic & foreign"),
    ])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["🌍 Squads", "💶 Value vs performance", "🏟️ Clubs", "📊 Demographics"])
    with t1:
        g = p.groupby("national_team").agg(Age=("age_at_tournament_start", "mean"), Height=("height_cm", "mean"), Value=("market_value_eur", "sum"), Players=("player_key", "size"), Clubs=("club", "nunique")).reset_index()
        g["Value €M"] = (g.Value / 1e6).round(0)
        g["Age"], g["Height"] = g.Age.round(1), g.Height.round(1)
        a, b = st.columns(2)
        with a:
            top = g.sort_values("Value €M", ascending=False).head(20)
            fig = go.Figure(go.Bar(y=top.national_team[::-1], x=top["Value €M"][::-1], orientation="h", marker_color=viz.GOLD))
            ui.plot(viz.style(fig, height=520, title="Squad market value (€M) – top 20", legend=False), key="sq_val")
        with b:
            fig = px.scatter(g, x="Age", y="Height", size="Value €M", text="national_team", color="Value €M", color_continuous_scale="Tealgrn")
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Squad age vs height (size = value)", legend=False), key="sq_ah")
        st.dataframe(g.drop(columns="Value").rename(columns={"national_team": "Team"}).sort_values("Value €M", ascending=False), hide_index=True, width="stretch", height=320)
    with t2:
        d = p[(p.minutes >= 270) & p.market_value_eur.notna()].copy()
        d["Value €M"] = d.market_value_eur / 1e6
        fig = px.scatter(d, x="Value €M", y="rating_avg", color="position_group", hover_name="player_name", hover_data=["national_team", "club", "minutes"], size=np.sqrt(d.minutes), log_x=True)
        fig.update_yaxes(title="Avg rating")
        ui.plot(viz.style(fig, height=520, title="Market value vs performance (≥ 270 min)"), key="sq_vp")
        d["score"] = (d.rating_avg - d.rating_avg.mean()) / d.rating_avg.std() - np.log10(d["Value €M"].clip(lower=0.1)) * 0.0
        d["value_rank"] = d["Value €M"].rank(pct=True) * 100
        d["rating_rank"] = d.rating_avg.rank(pct=True) * 100
        d["Bargain index"] = (d.rating_rank - d.value_rank).round(0)
        c1, c2 = st.columns(2)
        cols = ["player_name", "national_team", "position_group", "club", "Value €M", "rating_avg", "Bargain index"]
        ren = {"player_name": "Player", "national_team": "Team", "position_group": "Pos", "club": "Club", "rating_avg": "Rating"}
        c1.markdown("**Best value – high rating, low price**")
        c1.dataframe(d.sort_values("Bargain index", ascending=False).head(12)[cols].rename(columns=ren).round(2), hide_index=True, width="stretch")
        c2.markdown("**Expensive underperformers**")
        c2.dataframe(d.sort_values("Bargain index").head(12)[cols].rename(columns=ren).round(2), hide_index=True, width="stretch")
    with t3:
        c = p.groupby("club").agg(Players=("player_key", "size"), Minutes=("minutes", "sum"), Goals=("goals", "sum"), Assists=("assists", "sum"), Value=("market_value_eur", "sum")).reset_index()
        c["Value €M"] = (c.Value / 1e6).round(0)
        metric = st.radio("Rank clubs by", ["Players", "Minutes", "Goals", "Assists", "Value €M"], horizontal=True, key="sq_clubmetric")
        top = c.sort_values(metric, ascending=False).head(20)
        fig = go.Figure(go.Bar(y=top.club[::-1], x=top[metric][::-1], orientation="h", marker_color=viz.TEAM_A))
        ui.plot(viz.style(fig, height=560, title=f"Top 20 clubs by {metric.lower()} at the World Cup", legend=False), key="sq_club")
        sel = st.selectbox("Club", top.club.tolist(), key="sq_clubsel")
        st.dataframe(p[p.club == sel][["player_name", "national_team", "position_group", "minutes", "goals", "assists", "rating_avg"]].rename(columns={"player_name": "Player", "national_team": "Team", "position_group": "Pos", "minutes": "Min", "goals": "G", "assists": "A", "rating_avg": "Rating"}).round(2), hide_index=True, width="stretch")
    with t4:
        a, b = st.columns(2)
        with a:
            fig = px.histogram(p, x="age_at_tournament_start", color="position_group", nbins=25, barmode="overlay", opacity=0.65)
            fig.update_xaxes(title="Age")
            ui.plot(viz.style(fig, height=380, title="Age distribution"), key="sq_age")
        with b:
            fig = px.box(p, x="position_group", y="height_cm", color="position_group", points="all", hover_name="player_name")
            fig.update_layout(xaxis_title=None)
            ui.plot(viz.style(fig, height=380, title="Height by position", legend=False), key="sq_h")
        c1, c2 = st.columns(2)
        with c1:
            ft = p.groupby(["position_group", "preferred_foot"]).size().reset_index(name="n")
            fig = px.bar(ft, x="position_group", y="n", color="preferred_foot", barmode="stack")
            ui.plot(viz.style(fig, height=330, title="Preferred foot by position"), key="sq_foot")
        with c2:
            old = p.sort_values("age_at_tournament_start", ascending=False).head(8)[["player_name", "national_team", "age_at_tournament_start"]].rename(columns={"player_name": "Player", "national_team": "Team", "age_at_tournament_start": "Age"})
            young = p.sort_values("age_at_tournament_start").head(8)[["player_name", "national_team", "age_at_tournament_start"]].rename(columns={"player_name": "Player", "national_team": "Team", "age_at_tournament_start": "Age"})
            st.markdown("**Oldest**"); st.dataframe(old.round(1), hide_index=True, width="stretch")
            st.markdown("**Youngest**"); st.dataframe(young.round(1), hide_index=True, width="stretch")
