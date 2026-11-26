"""Knockout bracket (inferred from winners) with a team path explorer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

ROUNDS = ["Round of 32", "Round of 16", "Quarter-Finals", "Semi-Finals", "Final"]


def _build(m: pd.DataFrame):
    ko = m[m.stage.astype(str).isin(ROUNDS)].copy()
    ko["round"] = ko.stage.astype(str).map({r: i for i, r in enumerate(ROUNDS)})
    by_round = {i: ko[ko["round"] == i].sort_values("kickoff_utc") for i in range(len(ROUNDS))}
    children = {}
    for r in range(1, len(ROUNDS)):
        for x in by_round[r].itertuples():
            ch = by_round[r - 1][by_round[r - 1].winner.isin([x.home_team, x.away_team])]
            children[x.match_key] = ch.match_key.tolist()
    order = []

    def dfs(mk, r):
        kids = children.get(mk, []) if r > 0 else []
        if not kids:
            order.append(mk)
            return
        for k in kids:
            dfs(k, r - 1)

    final = by_round[len(ROUNDS) - 1].iloc[0].match_key
    dfs(final, len(ROUNDS) - 1)
    ypos = {mk: float(i) for i, mk in enumerate(order)}
    for r in range(1, len(ROUNDS)):
        for x in by_round[r].itertuples():
            kids = [k for k in children.get(x.match_key, []) if k in ypos]
            if kids:
                ypos[x.match_key] = float(np.mean([ypos[k] for k in kids]))
    return ko.set_index("match_key"), children, ypos


def render(data):
    m, tm = data["matches"], data["tm"]
    st.title("🏆 Knockout Bracket & Path to the Final")
    ko, children, ypos = _build(m)
    teams = sorted(set(ko.home_team) | set(ko.away_team))
    c1, _ = st.columns([1.2, 3])
    hi = c1.selectbox("Highlight team's path", ["(none)"] + teams, index=(teams.index(m[m.stage.astype(str) == "Final"].winner.iloc[0]) + 1), key="br_team")
    xg = tm.set_index(["match_key", "team"]).xg
    fig = go.Figure()
    W, H = 1.9, 0.72
    shapes, ann = [], []
    for mk, x in ko.iterrows():
        if mk not in ypos:
            continue
        cx, cy = x["round"] * 2.6, -ypos[mk]
        involved = hi != "(none)" and hi in (x.home_team, x.away_team)
        shapes.append(dict(type="rect", x0=cx, x1=cx + W, y0=cy - H / 2, y1=cy + H / 2, line=dict(color=viz.GOLD if involved else viz.THEME["border"], width=2.4 if involved else 1),
                           fillcolor="rgba(245,158,11,0.15)" if involved else viz.THEME["panel"], layer="below"))
        for i, (t, g, p) in enumerate(((x.home_team, x.home_goals, x.home_pens), (x.away_team, x.away_goals, x.away_pens))):
            win = x.winner == t
            ann.append(dict(x=cx + 0.08, y=cy + (0.17 if i == 0 else -0.17), xanchor="left", showarrow=False,
                            text=f"<b>{t}</b>" if win else t, font=dict(size=11, color=viz.THEME["text"] if win else viz.THEME["muted"])))
            pen = f" ({int(p)})" if x.went_to_penalties else ""
            ann.append(dict(x=cx + W - 0.08, y=cy + (0.17 if i == 0 else -0.17), xanchor="right", showarrow=False,
                            text=f"<b>{int(g)}{pen}</b>" if win else f"{int(g)}{pen}", font=dict(size=11, color=viz.gold_text() if win else viz.THEME["muted"])))
        for k in children.get(mk, []):
            if k in ypos:
                ky = -ypos[k]
                kx = ko.loc[k, "round"] * 2.6 + W
                mid = (kx + cx) / 2
                hl = hi != "(none)" and hi in (ko.loc[k, "home_team"], ko.loc[k, "away_team"]) and hi in (x.home_team, x.away_team)
                fig.add_trace(go.Scatter(x=[kx, mid, mid, cx], y=[ky, ky, cy, cy], mode="lines", showlegend=False, hoverinfo="skip",
                                         line=dict(color=viz.GOLD if hl else viz.THEME["border"], width=2.2 if hl else 1)))
        h = xg.get((mk, x.home_team), np.nan), xg.get((mk, x.away_team), np.nan)
        fig.add_trace(go.Scatter(x=[cx + W / 2], y=[cy], mode="markers", showlegend=False, marker=dict(size=26, opacity=0),
                                 text=f"{mk} · {x.date}<br>{x.home_team} {int(x.home_goals)}–{int(x.away_goals)} {x.away_team}<br>xG {h[0]:.2f} – {h[1]:.2f}", hovertemplate="%{text}<extra></extra>"))
    for i, r in enumerate(ROUNDS):
        ann.append(dict(x=i * 2.6 + W / 2, y=0.9, text=f"<b>{r}</b>", showarrow=False, font=dict(size=13, color=viz.TEAM_A)))
    fig.update_layout(shapes=shapes, annotations=ann, height=1000, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=6, r=6, t=10, b=6),
                      xaxis=dict(visible=False, range=[-0.2, 4 * 2.6 + W + 0.2], fixedrange=True), yaxis=dict(visible=False, range=[-max(ypos.values()) - 0.8, 1.4], fixedrange=True),
                      font=dict(color=viz.THEME["text"]), dragmode=False)
    ui.plot(fig, key="br_fig")
    third = m[m.stage.astype(str) == "Third Place"]
    if len(third):
        t = third.iloc[0]
        st.caption(f"Third-place match: {t.home_team} {int(t.home_goals)}–{int(t.away_goals)} {t.away_team} → {t.winner}")
    if hi != "(none)":
        st.markdown(f"### {hi} – road through the knockouts")
        p = tm[(tm.team == hi) & (tm.match_key.isin(ko.index))].merge(m[["match_key", "date", "went_to_penalties", "winner"]], on="match_key").sort_values("kickoff_utc")
        opp_xg = tm[["match_key", "team", "xg"]].rename(columns={"team": "opponent", "xg": "xg_against"})
        p = p.merge(opp_xg, on=["match_key", "opponent"], how="left")
        out = p[["match_key", "stage", "opponent", "goals_for", "goals_against", "xg", "xg_against", "possession_pct", "total_shots", "shots_on_target"]].copy()
        out.columns = ["Match", "Stage", "Opponent", "GF", "GA", "xG", "xG against", "Poss %", "Shots", "SoT"]
        st.dataframe(out.round(2), hide_index=True, width="stretch")
        fig = go.Figure()
        fig.add_bar(x=p.stage.astype(str) + " v " + p.opponent, y=p.xg, name="xG", marker_color=viz.TEAM_A)
        fig.add_bar(x=p.stage.astype(str) + " v " + p.opponent, y=p.xg_against, name="xG against", marker_color=viz.TEAM_B)
        fig.update_layout(barmode="group")
        ui.plot(viz.style(fig, height=300, title="xG for and against along the road"), key="br_xg")
