"""Result Simulator: what each team 'deserved', computed exactly from every shot's xG."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import simulate_matches


@st.cache_resource(show_spinner="Simulating all 104 matches…")
def _sim(_shots, _matches, key="sim"):
    return simulate_matches(_shots, _matches)


def render(data):
    m, shots = data["matches"], data["shots"]
    sim, mats = _sim(shots, m)
    st.title("🎲 Result Simulator – What Was Deserved?")
    st.caption("Every shot is an independent chance with its xG as the probability of scoring. Convolving all shots gives each team's exact goal distribution, "
               "and from that the probability of every scoreline and of a win, draw or loss (own goals count as fixed goals).")
    labels = m.sort_values("kickoff_utc").label.tolist()
    st.session_state.setdefault("sm_match", m[m.stage.astype(str) == "Final"].label.iloc[0])
    t1, t2 = st.tabs(["🎲 One match", "🏆 Tournament: luck & injustice"])
    with t1:
        lab = st.selectbox("Match", labels, key="sm_match")
        mr = m[m.label == lab].iloc[0]
        r = sim[sim.match_key == mr.match_key].iloc[0]
        ui.scoreboard(mr)
        ui.kpi_row([("Expected goals", f"{r.xg_h:.2f} – {r.xg_a:.2f}", f"{mr.home_team} – {mr.away_team}", True),
                    (f"{mr.home_team} win", f"{r.p_home * 100:.0f}%", ""), ("Draw", f"{r.p_draw * 100:.0f}%", ""), (f"{mr.away_team} win", f"{r.p_away * 100:.0f}%", ""),
                    ("Probability of the actual result", f"{r.p_actual_result * 100:.0f}%", {"H": f"{mr.home_team} won", "A": f"{mr.away_team} won", "D": "draw"}[r.actual])])
        deserved = {"H": mr.home_team, "A": mr.away_team, "D": "a draw"}[r.deserved]
        ui.insight(f"On shot quality alone the most likely outcome was <b>{deserved}</b>; the actual result had a <b>{r.p_actual_result * 100:.0f}%</b> chance and the exact scoreline "
                   f"<b>{int(r.gh)}–{int(r.ga)}</b> a <b>{r.p_actual_score * 100:.1f}%</b> chance.")
        a, b = st.columns([1.4, 1])
        with a:
            M = mats[mr.match_key][:6, :6]
            z = M * 100
            fig = go.Figure(go.Heatmap(z=z, x=list(range(6)), y=list(range(6)), text=[[f"{v:.1f}%" for v in row] for row in z], texttemplate="%{text}",
                                       colorscale=[[0, viz.THEME["panel2"]], [0.5, "#7dd3fc"], [1, "#fbbf24"]], showscale=False, xgap=2, ygap=2, textfont=dict(color="#0f172a", size=11),
                                       hovertemplate=f"{mr.home_team} %{{y}} – %{{x}} {mr.away_team}<br>%{{z:.2f}}%<extra></extra>"))
            gh, ga = min(int(r.gh), 5), min(int(r.ga), 5)
            fig.add_shape(type="rect", x0=ga - 0.5, x1=ga + 0.5, y0=gh - 0.5, y1=gh + 0.5, line=dict(color=viz.RED, width=4))
            fig.update_yaxes(title=f"{mr.home_team} goals", autorange="reversed", dtick=1)
            fig.update_xaxes(title=f"{mr.away_team} goals", dtick=1)
            ui.plot(viz.style(fig, height=430, title="Scoreline probabilities (red box = what happened)", legend=False), key="sm_heat")
        with b:
            fig = go.Figure(go.Bar(x=[r.p_home * 100, r.p_draw * 100, r.p_away * 100], y=[mr.home_team, "Draw", mr.away_team], orientation="h",
                                   marker_color=[viz.TEAM_A, viz.SLATE, viz.TEAM_B], text=[f"{v * 100:.0f}%" for v in (r.p_home, r.p_draw, r.p_away)], textposition="outside"))
            fig.update_xaxes(range=[0, 105]); fig.update_yaxes(autorange="reversed")
            ui.plot(viz.style(fig, height=250, title="Outcome probabilities", legend=False), key="sm_out")
            ui.kpi("xPts", f"{r.xpts_h:.2f} – {r.xpts_a:.2f}", f"actual points {int(r.pts_h)} – {int(r.pts_a)}")
        s = shots[(shots.match_key == mr.match_key) & ~shots.is_shootout]
        fig = viz.pitch(height=520, title="Every chance (size = xG)")
        viz.label_teams(fig, mr.home_team, mr.away_team)
        for t, flip in ((mr.home_team, False), (mr.away_team, True)):
            viz.add_shot_layer(fig, s[s.team == t], flip=flip, lines=True, name_prefix=f"{t[:3].upper()} · ")
        viz.attack_arrow(fig)
        ui.plot(fig, key="sm_shots")
    with t2:
        both = pd.concat([sim.assign(team=sim.home, xpts=sim.xpts_h, pts=sim.pts_h, xg=sim.xg_h, gf=sim.gh, ga=sim.ga), sim.assign(team=sim.away, xpts=sim.xpts_a, pts=sim.pts_a, xg=sim.xg_a, gf=sim.ga, ga=sim.gh)])
        g = both.groupby("team").agg(M=("match_key", "nunique"), Pts=("pts", "sum"), xPts=("xpts", "sum"), GF=("gf", "sum"), xG=("xg", "sum")).reset_index()
        g["Luck (Pts − xPts)"] = g.Pts - g.xPts
        ui.kpi_row([("Matches where the deserved side won", f"{(sim.deserved == sim.actual).mean() * 100:.0f}%", f"{int((sim.deserved == sim.actual).sum())} of {len(sim)}", True),
                    ("Upsets (< 25% result)", int((sim.p_actual_result < 0.25).sum()), "result had under 25% chance"), ("Luckiest team", g.sort_values("Luck (Pts − xPts)").iloc[-1].team, f"{g['Luck (Pts − xPts)'].max():+.1f} pts"),
                    ("Unluckiest team", g.sort_values("Luck (Pts − xPts)").iloc[0].team, f"{g['Luck (Pts − xPts)'].min():+.1f} pts")])
        st.write("")
        a, b = st.columns(2)
        with a:
            s_ = g.sort_values("Luck (Pts − xPts)")
            sel = pd.concat([s_.head(8), s_.tail(8)])
            fig = go.Figure(go.Bar(y=sel.team, x=sel["Luck (Pts − xPts)"], orientation="h", marker_color=[viz.RED if v < 0 else viz.GREEN for v in sel["Luck (Pts − xPts)"]]))
            ui.plot(viz.style(fig, height=470, title="Points above / below expectation", legend=False), key="sm_luck")
        with b:
            u = sim[(sim.actual != "D")].assign(upset=lambda d: d.p_actual_result).sort_values("p_actual_result").head(10)
            u = u.assign(Winner=np.where(u.actual == "H", u.home, u.away), Match=u.home + " " + u.gh.astype(str) + "–" + u.ga.astype(str) + " " + u.away)
            st.markdown("**Biggest upsets by shot quality**")
            st.dataframe(pd.DataFrame({"Match": u.match_key, "Result": u.Match, "Winner": u.Winner, "Win prob %": (u.p_actual_result * 100).round(1), "xG": u.xg_h.round(1).astype(str) + " – " + u.xg_a.round(1).astype(str)}), hide_index=True, width="stretch")
        st.dataframe(g.round(2).sort_values("xPts", ascending=False), hide_index=True, width="stretch", height=330)
        st.download_button("⬇️ Download all 104 simulated matches (CSV)", sim.round(4).to_csv(index=False).encode(), "wc2026_result_simulation.csv", "text/csv")
