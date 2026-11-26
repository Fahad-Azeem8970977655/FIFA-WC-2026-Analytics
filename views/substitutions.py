"""Substitution impact: how team performance changes in the 15 minutes after a change."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import substitution_windows


@st.cache_data(show_spinner="Measuring substitution impact…")
def _subs(_ev, _pm, key="subs"):
    return substitution_windows(_ev, _pm)


def render(data):
    sw = _subs(data["ev"], data["pm"])
    ev, m = data["ev"], data["matches"]
    st.title("🔁 Substitution Impact")
    st.caption("Substitution time = a bench player's first event. Impact compares the 15 minutes before and after each change (scaled per 15 min): xG difference, possession, field tilt and xT. "
               "Windows with less than 8 minutes either side are skipped.")
    ui.kpi_row([("Substitution windows", f"{len(sw):,}", f"{int(sw.n_subs.sum())} players", True), ("Avg xG-diff change", f"{sw.xgd_change.mean():+.3f}", "per 15 min after vs before"),
                ("Improved xG difference", f"{(sw.xgd_change > 0).mean() * 100:.0f}%", "of windows"), ("Avg possession change", f"{sw.poss_change.mean():+.1f} pts", ""), ("Avg tilt change", f"{sw.tilt_change.mean():+.1f} pts", "")])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["📊 Overview", "🛡️ Teams", "⏱️ One match", "🏅 Best & worst changes"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            bands = pd.cut(sw.minute, [29, 55, 65, 75, 85, 130], labels=["30–55", "56–65", "66–75", "76–85", "86+"])
            g = sw.assign(b=bands).groupby("b", observed=True).agg(n=("xgd_change", "size"), v=("xgd_change", "mean")).reset_index()
            fig = go.Figure(go.Bar(x=g.b.astype(str), y=g.v, marker_color=[viz.GREEN if v > 0 else viz.RED for v in g.v], text=[f"n={n}" for n in g.n], textposition="outside"))
            ui.plot(viz.style(fig, height=330, title="xG-difference change by minute of the substitution", legend=False), key="su_min")
        with c2:
            g = sw.groupby("state").agg(n=("xgd_change", "size"), v=("xgd_change", "mean"), poss=("poss_change", "mean")).reindex(["Leading", "Level", "Trailing"]).reset_index()
            fig = go.Figure()
            fig.add_bar(x=g.state, y=g.v, name="xG-diff change", marker_color=[viz.GREEN, viz.GOLD, viz.RED])
            ui.plot(viz.style(fig, height=330, title="…by game state when the change was made", legend=False), key="su_state")
        c1, c2 = st.columns(2)
        with c1:
            sw2 = sw.assign(pos=sw.positions.str.split(", ").str[0])
            g = sw2.groupby("pos").agg(n=("xgd_change", "size"), xgf=("xgf_change", "mean"), xga=("xga_change", "mean")).reset_index()
            fig = go.Figure()
            fig.add_bar(x=g.pos, y=g.xgf, name="xG for change", marker_color=viz.TEAM_A)
            fig.add_bar(x=g.pos, y=-g.xga, name="xG against reduction", marker_color=viz.GOLD)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=330, title="Effect by position of the player brought on"), key="su_pos")
        with c2:
            fig = px.scatter(sw, x="minute", y="xgd_change", color="state", hover_data=["team", "match_key", "players"], opacity=0.7)
            fig.add_hline(y=0, line=dict(color=viz.ref(), dash="dash"))
            ui.plot(viz.style(fig, height=330, title="Every substitution window"), key="su_sc")
    with t2:
        g = sw.groupby("team").agg(Windows=("xgd_change", "size"), xGD=("xgd_change", "mean"), Poss=("poss_change", "mean"), Tilt=("tilt_change", "mean"), xT=("xt_change", "mean")).reset_index()
        g = g[g.Windows >= 3].sort_values("xGD", ascending=False)
        fig = go.Figure(go.Bar(y=g.team[::-1], x=g.xGD[::-1], orientation="h", marker_color=[viz.GREEN if v > 0 else viz.RED for v in g.xGD[::-1]]))
        ui.plot(viz.style(fig, height=max(420, 18 * len(g)), title="Which teams' substitutions improved them most (xG-diff per 15 min)", legend=False), key="su_team")
        st.dataframe(g.round(3).rename(columns={"team": "Team", "xGD": "xG-diff change", "Poss": "Poss change", "Tilt": "Tilt change", "xT": "xT change"}), hide_index=True, width="stretch", height=300)
    with t3:
        labels = m.sort_values("kickoff_utc").label.tolist()
        st.session_state.setdefault("su_match", m[m.stage.astype(str) == "Final"].label.iloc[0])
        lab = st.selectbox("Match", labels, key="su_match")
        mr = m[m.label == lab].iloc[0]
        e = ev[(ev.match_key == mr.match_key) & (ev.period_ord < 5)]
        s = sw[sw.match_key == mr.match_key]
        mins = np.arange(0, int(e.minute.max()) + 1)
        fig = go.Figure()
        for team, col in ((mr.home_team, viz.TEAM_A), (mr.away_team, viz.TEAM_B)):
            x = e[(e.team == team) & (e.event_type == "shot")].groupby("minute").xg.sum().reindex(mins, fill_value=0)
            fig.add_scatter(x=mins, y=x.rolling(10, min_periods=1).sum(), name=f"{team} xG (10-min rolling)", line=dict(color=col, width=3, shape="spline"))
        for r in s.itertuples():
            fig.add_vline(x=r.minute, line=dict(color=viz.ref(), dash="dot"))
            fig.add_annotation(x=r.minute, y=1.02, yref="paper", text=f"🔁 {r.team[:3].upper()}", showarrow=False, font=dict(size=10))
        ui.plot(viz.style(fig, height=380, title="Rolling xG with substitution moments", legend=True), key="su_match_fig")
        if len(s):
            t = s[["team", "minute", "players", "state", "xgd_change", "poss_change", "tilt_change"]].round(2)
            t.columns = ["Team", "Minute", "Brought on", "State", "xG-diff change", "Poss change", "Tilt change"]
            st.dataframe(t, hide_index=True, width="stretch")
    with t4:
        c1, c2 = st.columns(2)
        cols = ["match_key", "team", "minute", "players", "state", "xgd_change", "poss_change"]
        ren = {"match_key": "Match", "team": "Team", "minute": "Min", "players": "Brought on", "state": "State", "xgd_change": "xG-diff Δ", "poss_change": "Poss Δ"}
        c1.markdown("**Changes that helped most**")
        c1.dataframe(sw.sort_values("xgd_change", ascending=False).head(12)[cols].round(2).rename(columns=ren), hide_index=True, width="stretch")
        c2.markdown("**Changes that backfired**")
        c2.dataframe(sw.sort_values("xgd_change").head(12)[cols].round(2).rename(columns=ren), hide_index=True, width="stretch")
        st.download_button("⬇️ Download substitution windows (CSV)", sw.round(3).to_csv(index=False).encode(), "wc2026_substitutions.csv", "text/csv")
