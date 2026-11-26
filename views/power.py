"""Power rankings: Elo ratings, expected points (Poisson xPts) and luck."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson

from core import ui, viz


@st.cache_data(show_spinner=False)
def _elo(_matches, key: str, k: float = 60.0):
    m = _matches.sort_values("kickoff_utc")
    r: dict[str, float] = {}
    hist = []
    for x in m.itertuples():
        rh, ra = r.get(x.home_team, 1500.0), r.get(x.away_team, 1500.0)
        we = 1 / (10 ** (-(rh - ra) / 400) + 1)
        gd = x.home_goals - x.away_goals
        w = 1.0 if gd > 0 else 0.0 if gd < 0 else 0.5
        if gd == 0 and x.went_to_penalties:
            w = 0.5
        n = abs(gd)
        g = 1 if n <= 1 else 1.5 if n == 2 else 1.75 + (n - 3) / 8
        delta = k * g * (w - we)
        r[x.home_team], r[x.away_team] = rh + delta, ra - delta
        hist.append(dict(match_key=x.match_key, date=x.kickoff_utc, stage=str(x.stage), team=x.home_team, elo=r[x.home_team], opp=x.away_team, delta=delta))
        hist.append(dict(match_key=x.match_key, date=x.kickoff_utc, stage=str(x.stage), team=x.away_team, elo=r[x.away_team], opp=x.home_team, delta=-delta))
    return pd.DataFrame(hist), r


def _xpts(xg_a: float, xg_b: float, n: int = 10) -> tuple[float, float, float]:
    pa, pb = poisson.pmf(np.arange(n), xg_a), poisson.pmf(np.arange(n), xg_b)
    M = np.outer(pa, pb)
    win, draw = np.tril(M, -1).sum(), np.trace(M)
    return win, draw, 1 - win - draw


def render(data):
    m, tm = data["matches"], data["tm"]
    st.title("📈 Power Rankings & Expected Points")
    hist, final = _elo(m, "elo")
    t1, t2 = st.tabs(["📈 Elo ratings", "🎲 xPts & luck"])
    with t1:
        ranking = pd.Series(final).sort_values(ascending=False)
        top = ranking.head(8).index.tolist()
        sel = st.multiselect("Teams", sorted(final), default=top, key="pw_teams")
        fig = go.Figure()
        for t in sel:
            h = hist[hist.team == t].sort_values("date")
            fig.add_trace(go.Scatter(x=list(range(0, len(h) + 1)), y=[1500] + h.elo.tolist(), mode="lines+markers", name=t,
                                     text=["Start"] + [f"vs {o} ({s})" for o, s in zip(h.opp, h.stage)], hovertemplate="%{text}<br>Elo %{y:.0f}<extra>" + t + "</extra>"))
        fig.update_xaxes(title="Matches played")
        fig.update_yaxes(title="Elo rating")
        ui.plot(viz.style(fig, height=450, title="Elo rating through the tournament"), key="pw_line")
        c1, c2 = st.columns([1, 1.3])
        with c1:
            tbl = ranking.reset_index()
            tbl.columns = ["Team", "Elo"]
            tbl["Elo"] = tbl.Elo.round(0)
            tbl.insert(0, "#", range(1, len(tbl) + 1))
            st.dataframe(tbl, hide_index=True, width="stretch", height=520)
        with c2:
            d = hist.copy()
            d["abs"] = d.delta.abs()
            best = d.sort_values("delta", ascending=False).head(10)
            best = best.assign(Result=[f"{r.team} vs {r.opp}" for r in best.itertuples()])[["match_key", "Result", "stage", "delta"]]
            best.columns = ["Match", "Result", "Stage", "Elo gain"]
            st.markdown("**Biggest rating gains (best performances vs expectation)**")
            st.dataframe(best.round(1), hide_index=True, width="stretch")
            st.caption("World-Football-Elo style: K = 60, goal-difference multiplier, neutral venues, penalty shoot-outs treated as draws. Everyone starts at 1500 (no pre-tournament prior).")
    with t2:
        opp = tm[["match_key", "team", "xg"]].rename(columns={"team": "opponent", "xg": "xg_opp"})
        d = tm.merge(opp, on=["match_key", "opponent"])
        d = d[(d.xg.notna()) & d.xg_opp.notna()].copy()
        res = d.apply(lambda r: _xpts(r.xg, r.xg_opp), axis=1, result_type="expand")
        d["pW"], d["pD"], d["pL"] = res[0], res[1], res[2]
        d["xpts"] = 3 * d.pW + d.pD
        d["pts"] = np.where(d.goals_for > d.goals_against, 3, np.where(d.goals_for == d.goals_against, 1, 0))
        scope = st.radio("Matches", ["All matches", "Group stage"], horizontal=True, key="pw_scope")
        if scope == "Group stage":
            d = d[d.stage.astype(str) == "Group Stage"]
        g = d.groupby("team").agg(M=("match_key", "nunique"), Pts=("pts", "sum"), xPts=("xpts", "sum"), GF=("goals_for", "sum"), xG=("xg", "sum"), GA=("goals_against", "sum"), xGA=("xg_opp", "sum")).reset_index()
        g["Luck (Pts − xPts)"] = (g.Pts - g.xPts).round(2)
        g["xG diff / match"] = ((g.xG - g.xGA) / g.M).round(2)
        g[["xPts", "xG", "xGA"]] = g[["xPts", "xG", "xGA"]].round(1)
        a, b = st.columns(2)
        with a:
            s = g.sort_values("Luck (Pts − xPts)")
            sel = pd.concat([s.head(10), s.tail(10)])
            fig = go.Figure(go.Bar(y=sel.team, x=sel["Luck (Pts − xPts)"], orientation="h", marker_color=[viz.RED if v < 0 else viz.GREEN for v in sel["Luck (Pts − xPts)"]]))
            ui.plot(viz.style(fig, height=520, title="Luckiest (right) and unluckiest (left) teams – points vs expected", legend=False), key="pw_luck")
        with b:
            fig = px.scatter(g, x="xPts", y="Pts", text="team", color="Luck (Pts − xPts)", color_continuous_scale=["#f87171", "#334155", "#22d3a6"], color_continuous_midpoint=0)
            mx = max(g.xPts.max(), g.Pts.max()) + 1
            fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color=viz.ref(), dash="dash"))
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Points vs expected points", legend=False), key="pw_sc")
        st.dataframe(g.sort_values("xPts", ascending=False), hide_index=True, width="stretch", height=380)
        st.caption("xPts: for each match, independent Poisson goals with each side's xG → P(win), P(draw); xPts = 3·P(win) + P(draw). Knockout shoot-outs count as draws in actual points.")
