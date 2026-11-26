"""Goalkeeper Lab: shots faced, placement, shot-stopping value and distribution."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def _faced(data, pk: str, team: str) -> tuple[pd.DataFrame, list[str]]:
    pm, shots = data["pm"], data["shots"]
    mk = pm[(pm.player_key == pk) & (pm.minutes >= 45)].match_key.tolist()
    f = shots[shots.match_key.isin(mk) & (shots.opponent == team) & ~shots.is_shootout & ~shots.isowngoal]
    return f, mk


@st.cache_data(show_spinner=False)
def _board(_data_key, _totals, _pm, _shots, _tm):
    totals, pm, shots, tm = _totals, _pm, _shots, _tm
    rows = []
    gks = totals[(totals.position_group == "GK") & (totals.minutes >= 90)]
    for r in gks.itertuples():
        mk = pm[(pm.player_key == r.player_key) & (pm.minutes >= 45)].match_key.tolist()
        f = shots[shots.match_key.isin(mk) & (shots.opponent == r.national_team) & ~shots.is_shootout & ~shots.isowngoal]
        on = f[f.result.isin(["Goal", "Saved", "Hit post"])]
        goals = int((on.result == "Goal").sum())
        saves = int((on.result == "Saved").sum())
        xgot = on.xgot.sum()
        cs = int(tm[tm.match_key.isin(mk) & (tm.team == r.national_team) & (tm.goals_against == 0)].shape[0])
        rows.append(dict(Keeper=r.player_name, Team=r.national_team, Min=int(r.minutes), Matches=len(mk), Faced=len(on), Saves=saves, Conceded=goals,
                         **{"Save %": round(saves / max(saves + goals, 1) * 100, 1), "xGOT faced": round(xgot, 2), "Goals prevented": round(xgot - goals, 2), "Clean sheets": cs}))
    return pd.DataFrame(rows)


def render(data):
    totals, pm, shots, tm, ev = data["totals"], data["pm"], data["shots"], data["tm"], data["ev"]
    st.title("🧤 Goalkeeper Lab")
    board = _board("gk", totals, pm, shots, tm)
    t1, t2 = st.tabs(["🧤 Keeper report", "🏆 League table"])
    with t1:
        gk = totals[(totals.position_group == "GK") & (totals.minutes > 0)]
        teams = sorted(gk.national_team.unique())
        c1, c2 = st.columns([1.2, 2])
        team = c1.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="gk_team")
        sq = gk[gk.national_team == team].sort_values("minutes", ascending=False)
        lab = {r.player_key: f"{r.player_name} · {int(r.minutes)} min" for r in sq.itertuples()}
        pk = c2.selectbox("Goalkeeper", list(lab), format_func=lab.get, key="gk_player")
        row = sq[sq.player_key == pk].iloc[0]
        f, mk = _faced(data, pk, team)
        on = f[f.result.isin(["Goal", "Saved", "Hit post"])]
        goals, saves = int((on.result == "Goal").sum()), int((on.result == "Saved").sum())
        xgot = on.xgot.sum()
        ui.kpi_row([
            ("Shots faced (on target)", f"{len(f)} ({len(on)})", f"{len(mk)} matches", True),
            ("Save %", f"{saves / max(saves + goals, 1) * 100:.0f}%", f"{saves} saves · {goals} conceded"),
            ("xGOT faced", f"{xgot:.2f}", f"vs {goals} conceded"),
            ("Goals prevented", f"{xgot - goals:+.2f}", "xGOT − goals"),
            ("Avg rating", f"{row.rating_avg:.2f}", f"{int(row.minutes)} min"),
        ])
        st.write("")
        a, b = st.columns([1.6, 1.2])
        with a:
            fig = viz.pitch(height=520, half=True, title="Shots faced – origin and where they went")
            viz.add_shot_layer(fig, f, lines=True)
            viz.attack_arrow(fig, label="Opponent attacking direction")
            ui.plot(fig, key="gk_map")
        with b:
            ui.plot(viz.goalmouth(f, title="Placement of shots faced (shooter's view)", height=290), key="gk_gm")
            st.markdown("**Save % by goal-mouth zone**")
            if on.empty:
                st.info("No on-target shots faced while this keeper was in goal (≥ 45 min).")
            else:
                z = on.assign(saved=(on.result == "Saved").astype(int)).groupby("gm_zone").agg(Faced=("xg", "size"), Saved=("saved", "sum")).reset_index()
                z["Save %"] = (z.Saved / z.Faced * 100).round(0)
                st.dataframe(z.rename(columns={"gm_zone": "Zone"}), hide_index=True, width="stretch", height=240)
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Distribution & command**")
        ev_k = ev[ev.player_key == pk]
        p = ev_k[(ev_k.event_type == "pass") & ev_k.end_x.notna()]
        long_share = (p.pass_len >= 30).mean() * 100 if len(p) else 0
        ui.kpi("Passes", f"{len(p)}", f"{p.ok.mean() * 100:.0f}% completed · {long_share:.0f}% long" if len(p) else "")
        c2.markdown("**Command of the area**")
        ui.kpi("High claims / punches", f"{int(row.get('ss_good_high_claim', 0) or 0)} / {int(row.get('ss_punches', 0) or 0)}", "good high claims · punches")
        c3.markdown("**Sweeping**")
        ui.kpi("Sweeper actions", f"{int(row.get('ss_accurate_keeper_sweeper', 0) or 0)}/{int(row.get('ss_total_keeper_sweeper', 0) or 0)}", "accurate / total")
        if len(p):
            fig = viz.pitch(height=430, title=f"{row.player_name} – distribution map")
            viz.add_pass_layer(fig, p, mode="By pass length", width=1.5, opacity=0.7)
            viz.attack_arrow(fig)
            ui.plot(fig, key="gk_pass")
        so = shots[(shots.opponent == team) & shots.is_shootout & shots.match_key.isin(mk)]
        pens = shots[(shots.opponent == team) & (shots.situation == "Penalty") & shots.match_key.isin(mk)]
        if len(pens):
            st.markdown("**Penalties faced** (in play and shoot-out)")
            st.dataframe(pens[["match_key", "player_name", "team", "minute", "result", "gm_zone", "is_shootout"]].rename(columns={"player_name": "Taker", "team": "Taker team", "gm_zone": "Placement", "is_shootout": "Shoot-out"}), hide_index=True, width="stretch")
    with t2:
        fig = px.scatter(board, x="xGOT faced", y="Goals prevented", text="Keeper", size="Faced", color="Save %", color_continuous_scale="Tealgrn", hover_data=["Team", "Min"])
        fig.add_hline(y=0, line=dict(color=viz.ref(), dash="dash"))
        fig.update_traces(textposition="top center", textfont_size=9)
        ui.plot(viz.style(fig, height=480, title="Shot-stopping: workload vs goals prevented", legend=False), key="gk_board_sc")
        st.dataframe(board.sort_values("Goals prevented", ascending=False), hide_index=True, width="stretch")
        st.download_button("⬇️ Download goalkeeper table (CSV)", board.to_csv(index=False).encode(), "wc2026_goalkeepers.csv", "text/csv")
