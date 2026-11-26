"""Best Matches: an excitement index for all 104 games, comebacks and 'matches like this'."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import excitement_table

COMP = [("Goals", "goals"), ("xG", "xg"), ("Shots", "shots"), ("Big chances", "big_chances"), ("Lead changes", "lead_changes"), ("Late goals (75'+)", "late_goals"), ("Closeness", "closeness")]


@st.cache_data(show_spinner=False)
def _exc(_shots, _matches, key="exc"):
    return excitement_table(_shots, _matches)


def render(data):
    m = data["matches"]
    ex = _exc(data["shots"], m)
    st.title("⭐ Best Matches – Excitement Index")
    st.caption("Index (0–100) = goals 25% · xG 15% · lead changes 15% · shots 10% · big chances 10% · late goals 10% · closeness of xG 10% · shoot-out 5%.")
    c1, c2 = st.columns([1.5, 3])
    stage = c1.multiselect("Stage", list(ex.stage.unique()), default=list(ex.stage.unique()), key="bm_stage")
    d = ex[ex.stage.isin(stage)].sort_values("score_total", ascending=False)
    top = d.iloc[0]
    ui.kpi_row([("Match of the tournament", f"{top.home} {top.score} {top.away}", f"{top.match_key} · index {top.score_total:.0f}", True), ("Most lead changes", int(d.lead_changes.max()), d.sort_values("lead_changes").iloc[-1].match_key),
                ("Biggest comeback", f"{int(d.comeback.max())}-goal", d.sort_values("comeback").iloc[-1].match_key), ("Average index", f"{d.score_total.mean():.0f}", "")])
    st.write("")
    t1, t2, t3 = st.tabs(["🏆 Ranking", "🔍 Match profile & similar", "🔁 Comebacks & drama"])
    with t1:
        n = st.slider("Matches shown", 5, 30, 15, key="bm_n")
        t = d.head(n)
        fig = go.Figure(go.Bar(y=(t.match_key + " · " + t.home + " " + t.score + " " + t.away)[::-1], x=t.score_total[::-1], orientation="h", marker_color=viz.GOLD))
        ui.plot(viz.style(fig, height=max(380, 24 * n), title="Most exciting matches", legend=False), key="bm_rank")
        show = d[["match_key", "stage", "home", "score", "away", "goals", "xg", "shots", "big_chances", "lead_changes", "late_goals", "comeback", "score_total"]].round(1)
        show.columns = ["Match", "Stage", "Home", "Score", "Away", "Goals", "xG", "Shots", "Big ch.", "Lead chg", "Late goals", "Comeback", "Index"]
        st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={"Index": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
        st.download_button("⬇️ Download ranking (CSV)", d.round(2).to_csv(index=False).encode(), "wc2026_excitement.csv", "text/csv")
    with t2:
        labels = m.set_index("match_key").label.to_dict()
        keys = d.match_key.tolist()
        mk = st.selectbox("Match", keys, format_func=labels.get, key="bm_match")
        row = ex[ex.match_key == mk].iloc[0]
        X = ex[[c for _, c in COMP]].astype(float)
        Z = (X - X.min()) / (X.max() - X.min()).replace(0, 1)
        a, b = st.columns([1, 1.2])
        with a:
            i = ex.index[ex.match_key == mk][0]
            ui.plot(viz.radar([l for l, _ in COMP], [round(v * 100) for v in Z.loc[i]], mk, viz.GOLD, height=400), key="bm_radar")
        with b:
            zn = Z.to_numpy() / np.maximum(np.linalg.norm(Z.to_numpy(), axis=1, keepdims=True), 1e-9)
            sim = zn @ zn[ex.index.get_loc(i)]
            near = [j for j in np.argsort(-sim) if j != ex.index.get_loc(i)][:8]
            st.markdown(f"**Matches like {row.home} {row.score} {row.away}**")
            st.dataframe(pd.DataFrame({"Match": ex.match_key.iloc[near].values, "Result": (ex.home.iloc[near] + " " + ex.score.iloc[near] + " " + ex.away.iloc[near]).values,
                                       "Similarity %": (sim[near] * 100).round(0), "Index": ex.score_total.iloc[near].round(0).values}), hide_index=True, width="stretch")
        s = data["shots"][(data["shots"].match_key == mk) & ~data["shots"].is_shootout]
        fig = viz.pitch(height=430, title="Chances in this match")
        mr = m[m.match_key == mk].iloc[0]
        viz.label_teams(fig, mr.home_team, mr.away_team)
        for t, flip in ((mr.home_team, False), (mr.away_team, True)):
            viz.add_shot_layer(fig, s[s.team == t], flip=flip, lines=True)
        viz.attack_arrow(fig)
        ui.plot(fig, key="bm_pitch")
    with t3:
        a, b = st.columns(2)
        with a:
            c = ex.sort_values(["comeback", "score_total"], ascending=False).head(10)
            st.markdown("**Biggest comebacks** (deficit overcome by the eventual winner)")
            st.dataframe(pd.DataFrame({"Match": c.match_key, "Result": c.home + " " + c.score + " " + c.away, "Deficit overcome": c.comeback}), hide_index=True, width="stretch")
        with b:
            l = ex.sort_values(["late_goals", "score_total"], ascending=False).head(10)
            st.markdown("**Most late drama** (goals from the 75th minute)")
            st.dataframe(pd.DataFrame({"Match": l.match_key, "Result": l.home + " " + l.score + " " + l.away, "Late goals": l.late_goals}), hide_index=True, width="stretch")
        fig = px.scatter(ex, x="xg", y="goals", color="score_total", size="shots", hover_name=ex.home + " " + ex.score + " " + ex.away, color_continuous_scale="YlOrRd")
        ui.plot(viz.style(fig, height=420, title="Goals vs xG (colour = excitement index)", legend=False), key="bm_sc")
