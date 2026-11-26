"""Team explorer: results, shot maps for/against, passing style & sequences."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    m, tm, shots, ev, seqs = data["matches"], data["tm"], data["shots"], data["ev"], data["seqs"]
    st.title("🛡️ Team Explorer")
    teams = sorted(tm.team.unique())
    c1, c2 = st.columns([1.2, 3])
    team = c1.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="tm_team")

    mt = tm[tm.team == team].merge(m[["match_key", "date", "home_team", "away_team", "home_goals", "away_goals", "went_to_penalties", "winner"]], on="match_key")
    mt = mt.sort_values("kickoff_utc")
    opts = mt.match_key.tolist()
    lab = {r.match_key: f"{r.match_key} · {r.stage} · vs {r.opponent} ({int(r.goals_for)}–{int(r.goals_against)})" for r in mt.itertuples()}
    sel = c2.multiselect("Matches included", opts, default=opts, format_func=lambda k: lab[k], key="tm_matches")
    if not sel:
        st.warning("Select at least one match.")
        return
    mt = mt[mt.match_key.isin(sel)]

    w = int((mt.goals_for > mt.goals_against).sum())
    d = int((mt.goals_for == mt.goals_against).sum())
    l = int((mt.goals_for < mt.goals_against).sum())
    opp_xg = tm.merge(mt[["match_key", "team"]].rename(columns={"team": "me"}), on="match_key")
    opp_xg = opp_xg[opp_xg.team != opp_xg.me]
    ui.kpi_row([
        ("Record", f"{w}W {d}D {l}L", f"{len(mt)} matches", True),
        ("Goals", f"{int(mt.goals_for.sum())} – {int(mt.goals_against.sum())}", f"GD {int(mt.goals_for.sum() - mt.goals_against.sum()):+d}"),
        ("xG for / against", f"{mt.xg.sum():.1f} / {opp_xg.xg.sum():.1f}", f"per match {mt.xg.mean():.2f} / {opp_xg.xg.mean():.2f}"),
        ("Possession", f"{mt.possession_pct.mean():.0f}%", "average"),
        ("Pass accuracy", f"{mt.fm_accurate_passes.sum() / mt.fm_passes.sum() * 100:.0f}%", f"{int(mt.fm_passes.sum()):,} passes"),
        ("Shots (on target)", f"{int(mt.total_shots.sum())} ({int(mt.shots_on_target.sum())})", f"{mt.total_shots.mean():.1f} per match"),
    ])
    st.write("")

    t1, t2, t3, t4 = st.tabs(["🎯 Shots For & Against", "🔀 Passing Style & Sequences", "🧱 Build-up to Goals", "📅 Match Log"])

    ev_t = ev[(ev.team == team) & ev.match_key.isin(sel)]
    sh_for = shots[(shots.team == team) & shots.match_key.isin(sel) & ~shots.is_shootout]
    sh_against = shots[(shots.opponent == team) & shots.match_key.isin(sel) & ~shots.is_shootout]

    with t1:
        a, b = st.columns(2)
        with a:
            fig = viz.pitch(height=520, half=True, title=f"{team} – shots created")
            viz.add_shot_layer(fig, sh_for, lines=True, team_color=viz.TEAM_A)
            viz.attack_arrow(fig)
            ui.plot(fig, key="tm_for")
        with b:
            fig = viz.pitch(height=520, half=True, title=f"Shots conceded by {team}")
            viz.add_shot_layer(fig, sh_against, lines=True, team_color=viz.TEAM_B)
            viz.attack_arrow(fig, label="Opponent attacking direction")
            ui.plot(fig, key="tm_against")
        a, b = st.columns(2)
        with a:
            ui.plot(viz.goalmouth(sh_for, title=f"{team} – where their shots went", height=290), key="tm_gm_for")
        with b:
            ui.plot(viz.goalmouth(sh_against, title="Where opponents' shots went", height=290), key="tm_gm_against")
        z = pd.concat([
            sh_for.groupby("zone").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).add_prefix("For "),
            sh_against.groupby("zone").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).add_prefix("Against "),
        ], axis=1).fillna(0).round(1)
        st.dataframe(z.reset_index().rename(columns={"index": "Origin zone", "zone": "Origin zone"}), hide_index=True, width="stretch")

    with t2:
        s_t = seqs[(seqs.team == team) & seqs.match_key.isin(sel)]
        long_s = s_t[s_t.n_passes >= 4]
        ui.kpi_row([
            ("Possession sequences", f"{len(s_t):,}", f"{len(long_s):,} with 4+ passes"),
            ("Avg passes / sequence", f"{s_t.n_passes.mean():.1f}", f"ex 1-pass: {s_t[s_t.n_passes > 1].n_passes.mean():.1f}"),
            ("Sequences ending in shot", f"{s_t.ends_in_shot.mean() * 100:.1f}%", f"{int(s_t.ends_in_shot.sum())} shots · {int(s_t.shot_goal.sum())} goals"),
            ("Started in own third", f"{(s_t.third_start.astype(str) == 'Defensive third').mean() * 100:.0f}%", "build-from-the-back share"),
            ("Progressive passes", int(ev_t.progressive.sum()), f"{ev_t.progressive.sum() / len(sel):.0f} per match"),
        ])
        st.write("")
        c1, c2 = st.columns([2.4, 1])
        with c1:
            mode = st.selectbox("Colour passes", viz.PASS_COLOR_MODES, index=2, key="tm_mode")
            c_a, c_b = st.columns(2)
            kind = c_a.radio("Show", ["Progressive passes", "Passes into the final third", "Key passes & assists", "All completed passes"], horizontal=True, key="tm_kind")
            heat = c_b.checkbox("Touch heat underlay", True, key="tm_heat")
            p = ev_t[(ev_t.event_type == "pass") & ev_t.end_x.notna()]
            if kind == "Progressive passes":
                p = p[p.progressive]
            elif kind == "Passes into the final third":
                p = p[p.ok & (p.x < 66.6) & (p.end_x >= 66.6)]
            elif kind == "Key passes & assists":
                p = p[p.is_key_pass | p.is_assist]
            else:
                p = p[p.ok]
            fig = viz.pitch(height=560)
            if heat:
                viz.add_heat(fig, ev_t[ev_t.event_type.isin(["pass", "touch", "dribble"])].x, ev_t[ev_t.event_type.isin(["pass", "touch", "dribble"])].y, opacity=0.5)
            viz.add_pass_layer(fig, p, mode=mode, width=1.4, opacity=0.75, max_passes=500)
            viz.attack_arrow(fig)
            ui.plot(fig, key="tm_pass")
            st.caption("Showing up to 500 randomly sampled passes for readability. Hover an arrow for passer → receiver.")
        with c2:
            fig = px.histogram(s_t[s_t.n_passes > 0], x="n_passes", nbins=25, color_discrete_sequence=[viz.TEAM_A])
            fig.update_layout(xaxis_title="Passes per sequence", yaxis_title="Sequences")
            ui.plot(viz.style(fig, height=260, title="Sequence length", legend=False), key="tm_hist")
            dirc = ev_t[(ev_t.event_type == "pass")].pass_dir.value_counts(normalize=True).mul(100).reindex(["Forward", "Sideways", "Backward"]).reset_index()
            dirc.columns = ["Direction", "%"]
            fig = px.bar(dirc, x="Direction", y="%", color="Direction", color_discrete_map={"Forward": viz.TEAM_A, "Sideways": viz.GOLD, "Backward": viz.PINK})
            ui.plot(viz.style(fig, height=250, title="Pass direction mix", legend=False), key="tm_dir")
        ui.section("Most used passing combinations")
        combo = ev_t[(ev_t.event_type == "pass") & ev_t.ok & ev_t.recipient.notna()].groupby(["player_name", "recipient"]).size().reset_index(name="Passes").sort_values("Passes", ascending=False).head(12)
        combo.columns = ["From", "To", "Completed passes"]
        st.dataframe(combo, hide_index=True, width="stretch")

    with t3:
        gl = data["goals"]
        gl = gl[(gl.scorer_team == team) & gl.match_key.isin(sel) & ~gl.isowngoal]
        if gl.empty:
            st.info("No goals scored in the selected matches.")
        else:
            st.markdown(f"**{len(gl)} goals** – every build-up move that ended in a goal (passes coloured by sequence).")
            ids = gl.seq_id.dropna().astype(int).tolist()
            p = ev[ev.seq_id.isin(ids) & (ev.event_type == "pass") & ev.end_x.notna()]
            fig = viz.pitch(height=600)
            viz.add_pass_layer(fig, p, mode="By sequence", width=2.2, opacity=0.85)
            viz.add_shot_layer(fig, shots[shots.fotmob_shot_id.isin(gl.fotmob_shot_id)], lines=True)
            viz.attack_arrow(fig)
            ui.plot(fig, key="tm_goalseq")
            tbl = gl.sort_values(["stage", "match_key", "minute_total"])[["match_key", "minute", "player_name", "assist_player", "pattern", "buildup_passes", "buildup_s", "zone", "gm_zone", "xg"]].copy()
            tbl.columns = ["Match", "Min", "Scorer", "Assist", "Pattern", "Passes in move", "Move (s)", "Strike zone", "Goal-mouth zone", "xG"]
            tbl["xG"] = tbl.xG.round(2)
            st.dataframe(tbl, hide_index=True, width="stretch")

    with t4:
        log = mt[["match_key", "stage", "date", "opponent", "goals_for", "goals_against", "xg", "possession_pct", "total_shots", "shots_on_target", "fm_passes", "fm_accurate_passes"]].copy()
        log["Result"] = np.where(log.goals_for > log.goals_against, "W", np.where(log.goals_for < log.goals_against, "L", "D"))
        log["xg"] = log.xg.round(2)
        log.columns = ["Match", "Stage", "Date", "Opponent", "GF", "GA", "xG", "Poss %", "Shots", "SoT", "Passes", "Acc. passes", "Result"]
        st.dataframe(log, hide_index=True, width="stretch")
        tot = data["totals"]
        sq = tot[tot.national_team == team].sort_values("minutes", ascending=False)[["player_name", "position_group", "club", "matches", "minutes", "goals", "assists", "xg", "xa", "rating_avg"]]
        sq.columns = ["Player", "Pos", "Club", "M", "Min", "G", "A", "xG", "xA", "Avg rating"]
        st.markdown("#### Squad")
        st.dataframe(sq.round(2), hide_index=True, width="stretch", height=420,
                     column_config={"Avg rating": st.column_config.ProgressColumn(min_value=5.5, max_value=9, format="%.2f")})
