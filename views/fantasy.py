"""Fantasy points and budget-optimised best XI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import fantasy_points, optimise_squad
from views.awards import FORMATIONS


def render(data):
    pm, tm, ev, shots, players = data["pm"], data["tm"], data["ev"], data["shots"], data["players"]
    st.title("🎮 Fantasy Points & Optimal XI")
    with st.expander("⚙️ Scoring rules (editable)", expanded=False):
        c = st.columns(5)
        rules = dict(
            goal_gk=c[0].number_input("Goal – GK", value=10, key="fa_ggk"), goal_def=c[0].number_input("Goal – DEF", value=6, key="fa_gdef"),
            goal_mid=c[1].number_input("Goal – MID", value=5, key="fa_gmid"), goal_fwd=c[1].number_input("Goal – FWD", value=4, key="fa_gfwd"),
            assist=c[2].number_input("Assist", value=3, key="fa_ast"), app=c[2].number_input("Appearance (<60')", value=1, key="fa_app"), app60=c[2].number_input("Appearance (60'+)", value=2, key="fa_app60"),
            cs_gk=c[3].number_input("Clean sheet – GK", value=4, key="fa_csgk"), cs_def=c[3].number_input("Clean sheet – DEF", value=4, key="fa_csdef"), cs_mid=c[3].number_input("Clean sheet – MID", value=1, key="fa_csmid"),
            save3=c[4].number_input("Per 3 saves (GK)", value=1, key="fa_sv"), card=c[4].number_input("Card penalty", value=1, key="fa_card"),
            pen_miss=c[4].number_input("Missed penalty", value=2, key="fa_pm"), own_goal=c[4].number_input("Own goal", value=2, key="fa_og"))
    pts = fantasy_points(pm, tm, ev, shots, rules)
    tot = pts.groupby(["player_key", "player_name", "team", "position_group"]).agg(Matches=("match_key", "nunique"), Minutes=("minutes", "sum"), Points=("points", "sum"), Goals=("goals", "sum"), Assists=("assists", "sum")).reset_index()
    tot["Pts / match"] = tot.Points / tot.Matches
    tot = tot.merge(players[["player_key", "market_value_eur"]], on="player_key", how="left")
    tot["price"] = np.clip(tot.market_value_eur.fillna(2e6) / 1e6 / 12, 4.0, 14.0).round(1)
    ui.kpi_row([("Top scorer (fantasy)", tot.sort_values("Points", ascending=False).iloc[0].player_name, f"{tot.Points.max():.0f} pts", True),
                ("Best per match (≥ 3 apps)", tot[tot.Matches >= 3].sort_values("Pts / match", ascending=False).iloc[0].player_name, f"{tot[tot.Matches >= 3]['Pts / match'].max():.1f} pts / match"),
                ("Players scored", len(tot), "all squads"), ("Avg points / match", f"{tot['Pts / match'].mean():.2f}", "")])
    st.write("")
    t1, t2, t3 = st.tabs(["🏆 Leaderboard", "💰 Optimal XI under budget", "🧩 Points anatomy"])
    with t1:
        c1, c2, c3 = st.columns([1.4, 1.2, 1.4])
        pos = c1.multiselect("Position", ["GK", "DEF", "MID", "FWD"], default=["GK", "DEF", "MID", "FWD"], key="fa_pos")
        mm = c2.slider("Min. matches", 1, 7, 2, key="fa_mm")
        by = c3.selectbox("Rank by", ["Points", "Pts / match"], key="fa_by")
        d = tot[tot.position_group.isin(pos) & (tot.Matches >= mm)].sort_values(by, ascending=False)
        top = d.head(20)
        fig = go.Figure(go.Bar(y=(top.player_name + " (" + top.team + ")")[::-1], x=top[by][::-1], orientation="h", marker_color=viz.GOLD))
        ui.plot(viz.style(fig, height=560, title=f"Top 20 – {by}", legend=False), key="fa_lb")
        st.dataframe(d.head(40)[["player_name", "team", "position_group", "Matches", "Minutes", "Goals", "Assists", "Points", "Pts / match", "price"]].round(2).rename(columns={"player_name": "Player", "team": "Team", "position_group": "Pos", "price": "Price"}), hide_index=True, width="stretch", height=380)
        st.download_button("⬇️ Download fantasy table (CSV)", d.round(2).to_csv(index=False).encode(), "wc2026_fantasy.csv", "text/csv")
    with t2:
        c1, c2, c3, c4 = st.columns(4)
        form = c1.selectbox("Formation", ["3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"], index=2, key="fa_form")
        budget = c2.slider("Budget (11 players)", 60.0, 150.0, 100.0, 1.0, key="fa_budget")
        mx = c3.slider("Max per country", 1, 5, 3, key="fa_max")
        minm = c4.slider("Min. matches played", 1, 7, 2, key="fa_minm")
        f = tuple(int(x) for x in form.split("-"))
        pool = tot[tot.Matches >= minm].reset_index(drop=True).assign(points=lambda d: d.Points)
        xi = optimise_squad(pool, budget, f, mx)
        if xi.empty:
            st.warning("No feasible squad – raise the budget or lower constraints.")
        else:
            xi = xi.sort_values(["position_group", "Points"], ascending=[True, False])
            cap = xi.sort_values("Points", ascending=False).iloc[0]
            ui.kpi_row([("Total points", f"{xi.Points.sum():.0f}", f"captain bonus: {cap.player_name} (+{cap.Points:.0f})", True), ("Cost", f"{xi.price.sum():.1f}", f"budget {budget:.0f}"), ("Countries", xi.team.nunique(), f"max {mx} each")])
            st.write("")
            order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
            fig = viz.pitch(height=620, title=f"Optimal {form} within budget")
            xs = {"GK": 6, "DEF": 24, "MID": 52, "FWD": 82}
            for g_, gdf in xi.groupby("position_group"):
                n = len(gdf)
                ys = np.linspace(15, 85, n) if n > 1 else [50]
                for (r, y) in zip(gdf.sort_values("Points", ascending=False).itertuples(), ys):
                    fig.add_trace(go.Scatter(x=[viz.tx(xs[g_])], y=[viz.ty(y)], mode="markers+text", showlegend=False, text=[f"{r.Points:.0f}"], textfont=dict(size=11, color="#0b1220"),
                                             marker=dict(size=36, color=viz.GOLD if r.player_key == cap.player_key else viz.TEAM_A, line=dict(color="#0b1220", width=2)),
                                             hovertemplate=f"<b>{r.player_name}</b> ({r.team})<br>{r.Points:.0f} pts · price {r.price}<extra></extra>"))
                    fig.add_annotation(x=viz.tx(xs[g_]), y=viz.ty(y) - 5.5, text=f"<b>{viz.short_name(r.player_name)}</b><br><span style='font-size:10px;color:#9fb3c8'>{r.team} · {r.price}</span>", showarrow=False, font=dict(size=12, color="#fff"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="fa_xi")
            st.dataframe(xi[["player_name", "team", "position_group", "Matches", "Goals", "Assists", "Points", "price"]].round(1).rename(columns={"player_name": "Player", "team": "Team", "position_group": "Pos", "price": "Price"}), hide_index=True, width="stretch")
            st.caption("Price = market value (€M) ÷ 12, clipped to 4.0–14.0. Solved exactly as an integer linear programme (formation, budget, max players per country).")
    with t3:
        comp = pts.groupby("position_group")[[c for c in pts.columns if c.startswith("pts_")]].sum()
        comp.columns = [c.replace("pts_", "").title() for c in comp.columns]
        fig = px.bar(comp.reset_index().melt(id_vars="position_group", var_name="Component", value_name="Points"), x="position_group", y="Points", color="Component", barmode="stack")
        ui.plot(viz.style(fig, height=420, title="Where fantasy points come from, by position"), key="fa_comp")
        pn = st.selectbox("Player", tot.sort_values("Points", ascending=False).player_name.head(60).tolist(), key="fa_player")
        pp = pts[pts.player_name == pn].merge(data["matches"][["match_key", "kickoff_utc"]], on="match_key").sort_values("kickoff_utc")
        fig = go.Figure(go.Bar(x=pp.match_key, y=pp.points, marker_color=viz.GOLD, text=pp.points.astype(int), textposition="outside"))
        ui.plot(viz.style(fig, height=300, title=f"{pn} – points by match", legend=False), key="fa_pmatch")
