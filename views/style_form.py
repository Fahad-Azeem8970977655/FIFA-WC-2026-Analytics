"""Team style DNA, form tracking and schedule / fatigue analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.metrics import kmeans

STYLE = [("Possession %", "possession_pct", True), ("Field tilt %", "field_tilt", True), ("PPDA (press)", "ppda", False), ("Defensive line", "def_line", True),
         ("Forward pass %", "fwd_share", True), ("Long balls %", "long_ball_share", True), ("Pass length (m)", "avg_pass_len", True), ("Passes / sequence", "seq_passes", True),
         ("High turnovers", "high_turnovers", True), ("xT created", "xt", True), ("Box entries", "box_entries", True), ("Shots", "total_shots", True),
         ("Crosses completed", "fm_accurate_crosses", True), ("Set-play xG share %", "setplay_share", True), ("Corners", "corners", True), ("Tackles", "fm_tackles", True)]


@st.cache_data(show_spinner=False)
def _style_table(_tm, _tact, key="style"):
    tm, tact = _tm.copy(), _tact
    tm["setplay_share"] = tm.fm_xg_set_play / tm.xg.replace(0, np.nan) * 100
    a = tm.groupby("team")[["possession_pct", "total_shots", "fm_accurate_crosses", "setplay_share", "corners", "fm_tackles"]].mean()
    b = tact.groupby("team")[["field_tilt", "ppda", "def_line", "fwd_share", "long_ball_share", "avg_pass_len", "seq_passes", "high_turnovers", "xt", "box_entries"]].mean()
    return a.join(b).dropna()


def _label(cent, names, j):
    o = np.argsort(-cent[j])
    return f"{names[o[0]]} · {names[o[1]]}"


def render(data):
    tm, tact, pm, ev, m = data["tm"], data["tact"], data["pm"], data["ev"], data["matches"]
    st.title("🧭 Team Style, Form & Schedule")
    t1, t2, t3 = st.tabs(["🧬 Style DNA", "📈 Form tracker", "😮‍💨 Schedule & fatigue"])
    with t1:
        tbl = _style_table(tm, tact)
        names = [s[0] for s in STYLE]
        cols = [s[1] for s in STYLE]
        X = tbl[cols].to_numpy(float)
        Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        sign = np.array([1 if s[2] else -1 for s in STYLE])  # press: lower PPDA = more intense
        k = st.slider("Number of style clusters", 3, 7, 5, key="sd_k")
        lab, cent = kmeans(Z * sign, k)
        tbl["cluster"] = [f"S{c + 1} · {_label(cent, names, c)}" for c in lab]
        U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        pc = Z @ Vt[:2].T
        tbl["pc1"], tbl["pc2"] = pc[:, 0], pc[:, 1]
        a, b = st.columns([1.6, 1])
        with a:
            fig = px.scatter(tbl.reset_index(), x="pc1", y="pc2", color="cluster", text="team", size=[14] * len(tbl))
            fig.update_traces(textposition="top center", textfont_size=9)
            fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
            ui.plot(viz.style(fig, height=560, title="Team style map (PCA of 16 style indicators)"), key="sd_map")
        with b:
            team = st.selectbox("Team", sorted(tbl.index), index=sorted(tbl.index).index("Spain") if "Spain" in tbl.index else 0, key="sd_team")
            i = list(tbl.index).index(team)
            zt = Z[i] * sign
            fig = go.Figure(go.Bar(y=names[::-1], x=zt[::-1], orientation="h", marker_color=[viz.GREEN if v > 0 else viz.RED for v in zt[::-1]]))
            ui.plot(viz.style(fig, height=470, title=f"{team} style DNA (z-score; press shown as intensity)", legend=False), key="sd_dna")
            zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
            sim = zn @ zn[i]
            near = [j for j in np.argsort(-sim) if j != i][:5]
            st.markdown(f"**Cluster:** {tbl.cluster.iloc[i]}")
            st.markdown("**Most similar teams:** " + ", ".join(f"{tbl.index[j]} ({sim[j] * 100:.0f}%)" for j in near))
        summ = tbl.groupby("cluster").apply(lambda d: pd.Series({"Teams": len(d), "Members": ", ".join(d.index)}), include_groups=False).reset_index()
        st.dataframe(summ.rename(columns={"cluster": "Style cluster"}), hide_index=True, width="stretch")
        st.download_button("⬇️ Download style table (CSV)", tbl.drop(columns=["pc1", "pc2"]).round(3).reset_index().to_csv(index=False).encode(), "wc2026_team_style.csv", "text/csv")
    with t2:
        mode = st.radio("Track", ["Team", "Player"], horizontal=True, key="fm_mode")
        if mode == "Team":
            team = st.selectbox("Team", sorted(tm.team.unique()), key="fm_team")
            t = tm[tm.team == team].sort_values("kickoff_utc").copy()
            opp = tm[["match_key", "team", "xg"]].rename(columns={"team": "opponent", "xg": "xga"})
            t = t.merge(opp, on=["match_key", "opponent"], how="left")
            t = t.merge(tact[["match_key", "team", "xt", "field_tilt", "ppda"]], on=["match_key", "team"], how="left")
            rt = pm[pm.team == team].groupby("match_key").apply(lambda d: np.average(d.rating_avg.fillna(d.rating_avg.mean()), weights=d.minutes.clip(lower=1)), include_groups=False).rename("rating")
            t = t.merge(rt, on="match_key", how="left")
            t["lbl"] = t.stage.astype(str).str.replace("Group Stage", "Grp") + " v " + t.opponent
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                fig.add_bar(x=t.lbl, y=t.xg, name="xG", marker_color=viz.TEAM_A)
                fig.add_bar(x=t.lbl, y=t.xga, name="xG against", marker_color=viz.TEAM_B)
                fig.add_scatter(x=t.lbl, y=(t.xg - t.xga).rolling(2, min_periods=1).mean(), name="xG diff (2-match avg)", line=dict(color=viz.GOLD, width=3))
                fig.update_layout(barmode="group")
                ui.plot(viz.style(fig, height=380, title="xG for / against by match"), key="fm_xg")
            with c2:
                fig = go.Figure()
                fig.add_scatter(x=t.lbl, y=t.rating, name="Team rating", mode="lines+markers", line=dict(color=viz.GREEN, width=3))
                fig.add_scatter(x=t.lbl, y=t.possession_pct / 10, name="Possession /10", mode="lines+markers", line=dict(color=viz.PURPLE, width=2, dash="dot"))
                ui.plot(viz.style(fig, height=380, title="Team rating & possession by match"), key="fm_rating")
            out = t[["match_key", "stage", "opponent", "goals_for", "goals_against", "xg", "xga", "xt", "possession_pct", "field_tilt", "ppda", "rating"]].round(2)
            out.columns = ["Match", "Stage", "Opponent", "GF", "GA", "xG", "xGA", "xT", "Poss %", "Tilt %", "PPDA", "Rating"]
            st.dataframe(out, hide_index=True, width="stretch")
        else:
            totals = data["totals"]
            teams = sorted(totals.national_team.unique())
            c1, c2 = st.columns([1, 2])
            team = c1.selectbox("Team", teams, key="fm_pteam")
            sq = totals[totals.national_team == team].sort_values("minutes", ascending=False)
            keys = sq.player_key.tolist()
            lab = {r.player_key: f"{r.player_name} · {int(r.minutes)} min" for r in sq.itertuples()}
            pk = c2.selectbox("Player", keys, format_func=lab.get, key="fm_pplayer")
            p = pm[pm.player_key == pk].sort_values("kickoff_utc")
            p["lbl"] = p.stage.astype(str).str.replace("Group Stage", "Grp") + " v " + p.opponent
            p["roll"] = p.rating_avg.rolling(2, min_periods=1).mean()
            fig = go.Figure()
            fig.add_bar(x=p.lbl, y=p.minutes, name="Minutes", marker_color="#334155", yaxis="y2", opacity=0.5)
            fig.add_scatter(x=p.lbl, y=p.rating_avg, name="Rating", mode="lines+markers", line=dict(color=viz.TEAM_A, width=3), marker=dict(size=10, color=viz.GOLD))
            fig.add_scatter(x=p.lbl, y=p.roll, name="2-match avg", line=dict(color=viz.GREEN, dash="dot", width=2))
            fig.update_layout(yaxis=dict(range=[5, 10]), yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 150], title="Minutes"))
            ui.plot(viz.style(fig, height=400, title="Match ratings & minutes"), key="fm_pform")
            out = p[["match_key", "stage", "opponent", "minutes", "rating_avg", "goals", "assists", "xg", "xa", "touches"]].round(2)
            out.columns = ["Match", "Stage", "Opponent", "Min", "Rating", "G", "A", "xG", "xA", "Touches"]
            st.dataframe(out, hide_index=True, width="stretch")
    with t3:
        has_et = ev[ev.period_ord >= 3].groupby("match_key").size().index
        t = tm.copy()
        t["kickoff_utc"] = pd.to_datetime(t.kickoff_utc)
        t = t.sort_values(["team", "kickoff_utc"])
        t["prev_ko"] = t.groupby("team").kickoff_utc.shift(1)
        t["rest_days"] = (t.kickoff_utc - t.prev_ko).dt.total_seconds() / 86400
        t["prev_match"] = t.groupby("team").match_key.shift(1)
        t["prev_et"] = t.prev_match.isin(has_et)
        t = t.merge(m[["match_key"]].assign(), on="match_key")
        opp = tm[["match_key", "team", "xg"]].rename(columns={"team": "opponent", "xg": "xga"})
        t = t.merge(opp, on=["match_key", "opponent"], how="left")
        t["xg_diff"] = t.xg - t.xga
        t["pts"] = np.where(t.goals_for > t.goals_against, 3, np.where(t.goals_for == t.goals_against, 1, 0))
        d = t.dropna(subset=["rest_days"])
        d["bucket"] = pd.cut(d.rest_days, [0, 3.5, 4.5, 20], labels=["≤ 3 days", "4 days", "5+ days"])
        g = d.groupby("bucket", observed=True).agg(Matches=("match_key", "size"), km=("ss_kilometers_covered", "mean"), sprints=("ss_number_of_sprints", "mean"), xg_diff=("xg_diff", "mean"), pts=("pts", "mean")).reset_index()
        ui.kpi_row([("Avg rest between matches", f"{d.rest_days.mean():.1f} days", f"min {d.rest_days.min():.1f}", True), ("Played after extra time", int(d.prev_et.sum()), "team-matches"),
                    ("Shortest rest", f"{d.rest_days.min():.1f} days", d.sort_values('rest_days').iloc[0].team)])
        st.write("")
        a, b = st.columns(2)
        with a:
            fig = px.scatter(d, x="rest_days", y="ss_kilometers_covered", color="prev_et", hover_data=["team", "opponent"], trendline=None)
            if len(d) > 5:
                z = np.polyfit(d.rest_days, d.ss_kilometers_covered.fillna(d.ss_kilometers_covered.mean()), 1)
                xs = np.linspace(d.rest_days.min(), d.rest_days.max(), 20)
                fig.add_scatter(x=xs, y=np.polyval(z, xs), name="trend", line=dict(color=viz.GOLD, dash="dash"))
            fig.update_xaxes(title="Days of rest"); fig.update_yaxes(title="Team km covered")
            ui.plot(viz.style(fig, height=420, title="Rest vs distance covered (colour = previous match went to extra time)"), key="sf_rest")
        with b:
            fig = go.Figure()
            fig.add_bar(x=g.bucket.astype(str), y=g.xg_diff, name="xG difference", marker_color=viz.TEAM_A)
            fig.add_bar(x=g.bucket.astype(str), y=g.pts, name="Points / match", marker_color=viz.GOLD)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=420, title="Performance by rest period"), key="sf_perf")
        st.dataframe(g.round(2).rename(columns={"bucket": "Rest", "km": "km / match", "sprints": "Sprints / match", "xg_diff": "xG diff", "pts": "Points / match"}), hide_index=True, width="stretch")
        load = t.groupby("team").agg(Matches=("match_key", "nunique"), AvgRest=("rest_days", "mean"), ET=("match_key", lambda s: int(s.isin(has_et).sum()))).reset_index().round(1)
        st.markdown("**Workload by team**")
        st.dataframe(load.sort_values(["Matches", "ET"], ascending=False).rename(columns={"team": "Team", "AvgRest": "Avg rest (days)", "ET": "Extra-time matches"}), hide_index=True, width="stretch", height=320)
