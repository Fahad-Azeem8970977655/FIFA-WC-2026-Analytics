"""Player explorer: profile, percentile radar, shot map, pass map, touch heat, match log."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

RADAR = {
    "FWD": [("Goals /90", "goals", True), ("xG /90", "xg", True), ("Shots /90", "shots", True), ("xA /90", "xa", True),
            ("Dribbles /90", "fm_successful_dribbles", True), ("Box touches /90", "fm_touches_in_opposition_box", True), ("xT /90", "xt", True), ("Avg rating", "rating_avg", False)],
    "MID": [("xA /90", "xa", True), ("Chances created /90", "fm_chances_created", True), ("Final-third passes /90", "fm_passes_into_final_third", True),
            ("Pass accuracy %", "pass_accuracy_pct", False), ("Tackles /90", "fm_tackles", True), ("Recoveries /90", "fm_recoveries", True), ("xT /90", "xt", True), ("Avg rating", "rating_avg", False)],
    "DEF": [("Tackles /90", "fm_tackles", True), ("Interceptions /90", "fm_interceptions", True), ("Clearances /90", "fm_clearances", True),
            ("Aerials won /90", "fm_aerial_duels_won", True), ("Passes completed /90", "passes_completed", True), ("Recoveries /90", "fm_recoveries", True), ("Avg rating", "rating_avg", False)],
    "GK": [("Saves /90", "saves", True), ("Pass accuracy %", "pass_accuracy_pct", False), ("Passes completed /90", "passes_completed", True), ("Avg rating", "rating_avg", False)],
}


def _percentiles(totals: pd.DataFrame, row: pd.Series, pos: str | None = None) -> tuple[list[str], list[float]]:
    pos = pos or row.position_group
    pool = totals[(totals.position_group == pos) & (totals.minutes >= 180)].copy()
    labels, vals = [], []
    for lbl, col, per90 in RADAR.get(pos, RADAR["MID"]):
        series = pool[col].fillna(0) / pool.minutes * 90 if per90 else pool[col]
        mine = (row[col] if pd.notna(row[col]) else 0)
        mine = mine / row.minutes * 90 if per90 and row.minutes else mine
        pct = (series < mine).mean() * 100 + 0.5 * (series == mine).mean() * 100
        labels.append(lbl)
        vals.append(round(float(pct), 0))
    return labels, vals


def render(data):
    totals, players, pm, ev, shots = data["totals"], data["players"], data["pm"], data["ev"], data["shots"]
    st.title("👤 Player Explorer")
    c1, c2 = st.columns([1.2, 2])
    teams = sorted(totals.national_team.dropna().unique())
    team = c1.selectbox("Team", teams, index=teams.index("Argentina") if "Argentina" in teams else 0, key="pl_team")
    squad = totals[totals.national_team == team].sort_values("minutes", ascending=False)
    names = squad.player_key.tolist()
    nm = {r.player_key: f"{r.player_name} · {r.position_group} · {int(r.minutes)} min" for r in squad.itertuples()}
    pk = c2.selectbox("Player", names, format_func=lambda k: nm[k], key="pl_player")
    row = squad[squad.player_key == pk].iloc[0]
    info = players[players.player_key == pk].iloc[0]

    st.markdown(
        f"<div class='scoreboard'><div class='meta'>{info.national_team} · {info.primary_position} · #{'' if pd.isna(info.shirt_number) else int(info.shirt_number)}</div>"
        f"<div class='row'><div class='team' style='text-align:center'>{row.player_name}</div></div>"
        f"<div class='pens'>{info.club} · age {info.age_at_tournament_start:.0f} · {'' if pd.isna(info.height_cm) else str(int(info.height_cm)) + ' cm · '}"
        f"{info.preferred_foot} foot · market value {'–' if pd.isna(info.market_value_eur) else '€' + format(info.market_value_eur / 1e6, '.1f') + 'M'}</div></div>",
        unsafe_allow_html=True)
    ui.kpi_row([
        ("Matches / minutes", f"{int(row.matches)} / {int(row.minutes)}", f"{int(row.starts)} starts", True),
        ("Goals / assists", f"{int(row.goals)} / {int(row.assists)}", f"xG {row.xg:.2f} · xA {row.xa:.2f}"),
        ("Shots (on target)", f"{int(row.shots)} ({int(row.shots_on_target)})", f"{row.shots_per90:.1f} per 90"),
        ("Passing", f"{int(row.passes_completed)}/{int(row.passes_attempted)}", f"{row.pass_accuracy_pct:.0f}% accuracy"),
        ("Threat added (xT)", f"{row.xt:.2f}", f"{row.xt_per90:.2f} per 90"),
        ("Avg rating", f"{row.rating_avg:.2f}", f"FotMob {row.rating_fotmob_avg:.2f} · SofaScore {row.rating_sofascore_avg:.2f}"),
    ])
    st.write("")

    t1, t2, t3, t4 = st.tabs(["📡 Profile", "🎯 Shots", "🔀 Passing", "📅 Match by match"])
    ev_p = ev[ev.player_key == pk]
    sh_p = shots[(shots.player_key == pk) & ~shots.is_shootout]

    with t1:
        a, b = st.columns([1, 1.3])
        with a:
            labels, vals = _percentiles(totals, row)
            ui.plot(viz.radar(labels, vals, row.player_name, height=400), key="pl_radar")
            st.caption(f"Percentile rank vs all {row.position_group}s with ≥ 180 minutes (per-90 where marked).")
        with b:
            fig = viz.pitch(height=420, title="Touch heat-map (all on-ball actions)")
            t = ev_p[ev_p.event_type.isin(["pass", "touch", "dribble", "shot", "tackle", "interception", "recovery", "clearance"])]
            viz.add_heat(fig, t.x, t.y, sigma=1.2, opacity=0.9)
            viz.attack_arrow(fig)
            ui.plot(fig, key="pl_heat")
        hp = data["heat"][data["heat"].player_key == pk]
        if len(hp):
            fig = viz.pitch(height=420, title=f"Provider heat-map – all presence on the pitch ({len(hp):,} points)")
            viz.add_heat(fig, hp.x, hp.y, sigma=1.4, opacity=0.9)
            fig.add_trace(go.Scatter(x=[viz.tx(hp.x.mean())], y=[viz.ty(hp.y.mean())], mode="markers+text", text=["avg position"], textposition="top center",
                                     marker=dict(size=14, color="#fff", symbol="cross"), showlegend=False, hoverinfo="skip"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="pl_provider_heat")
        defs = ev_p[ev_p.event_type.isin(["tackle", "interception", "recovery", "clearance", "aerial"])]
        if len(defs):
            fig = viz.pitch(height=420, title="Defensive actions")
            cmap = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN, "clearance": viz.GOLD, "aerial": viz.PURPLE}
            for k, sub in defs.groupby("event_type"):
                fig.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{k.title()} ({len(sub)})",
                                         marker=dict(color=cmap[k], size=9, opacity=0.85, symbol=np.where(sub.ok, "circle", "x").tolist(), line=dict(color="#0b1220", width=0.5)),
                                         text=[f"{int(r.minute)}' · {'won' if r.ok else 'lost'}" for r in sub.itertuples()], hovertemplate="%{text}<extra></extra>"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="pl_def")

    with t2:
        if sh_p.empty:
            st.info("No shots recorded for this player.")
        else:
            a, b = st.columns([2, 1.2])
            with a:
                fig = viz.pitch(height=520, half=True, title=f"{row.player_name} – shots & goals")
                viz.add_shot_layer(fig, sh_p, lines=True)
                viz.attack_arrow(fig)
                ui.plot(fig, key="pl_shots")
            with b:
                ui.plot(viz.goalmouth(sh_p, title="Where the shots went", height=300), key="pl_gm")
                ui.kpi("Goals vs xG", f"{int(sh_p.is_goal.sum())} vs {sh_p.xg.sum():.2f}", f"{sh_p.is_goal.sum() - sh_p.xg.sum():+.2f} vs expectation")
                st.write("")
                zc = sh_p.groupby("zone").agg(Shots=("xg", "size"), Goals=("is_goal", "sum")).reset_index().rename(columns={"zone": "Origin zone"})
                st.dataframe(zc, hide_index=True, width="stretch")

    with t3:
        p = ev_p[(ev_p.event_type == "pass") & ev_p.end_x.notna()]
        if p.empty:
            st.info("No pass data for this player.")
        else:
            c1, c2, c3 = st.columns(3)
            mode = c1.selectbox("Colour passes", viz.PASS_COLOR_MODES, index=4, key="pl_mode")
            kind = c2.radio("Show", ["All", "Completed", "Key passes & assists", "Progressive", "Top 25 by xT"], horizontal=True, key="pl_kind")
            mats = sorted(p.match_key.unique())
            msel = c3.multiselect("Matches", mats, default=mats, key="pl_mats")
            p = p[p.match_key.isin(msel)]
            if kind == "Completed":
                p = p[p.ok]
            elif kind == "Key passes & assists":
                p = p[p.is_key_pass | p.is_assist]
            elif kind == "Progressive":
                p = p[p.progressive]
            elif kind == "Top 25 by xT":
                p = p.nlargest(25, "xt")
            a, b = st.columns([2.4, 1])
            with a:
                fig = viz.pitch(height=560, title=f"{row.player_name} – passes ({len(p)})")
                viz.add_pass_layer(fig, p, mode=mode, width=1.8, opacity=0.8, max_passes=500)
                viz.attack_arrow(fig)
                ui.plot(fig, key="pl_pass")
            with b:
                recv = ev[(ev.recipient == row.player_name) & (ev.team == team)].groupby("player_name").size().sort_values(ascending=False).head(8)
                sent = p[p.recipient.notna()].groupby("recipient").size().sort_values(ascending=False).head(8)
                st.markdown("**Passes to**")
                st.dataframe(sent.reset_index().rename(columns={"recipient": "Player", 0: "Passes"}), hide_index=True, width="stretch")
                st.markdown("**Receives from**")
                st.dataframe(recv.reset_index().rename(columns={"player_name": "Player", 0: "Passes"}), hide_index=True, width="stretch")

    with t4:
        mm = pm[pm.player_key == pk].merge(data["matches"][["match_key", "date", "home_team", "away_team", "home_goals", "away_goals"]], on="match_key")
        mm = mm.sort_values("kickoff_utc")
        fig = go.Figure(go.Scatter(x=mm.match_key + " v " + mm.opponent, y=mm.rating_avg, mode="lines+markers",
                                   line=dict(color=viz.TEAM_A, width=3), marker=dict(size=10, color=viz.GOLD)))
        fig.update_yaxes(range=[5, 10.2], title="Rating")
        ui.plot(viz.style(fig, height=260, title="Rating by match", legend=False), key="pl_rating")
        out = mm[["match_key", "date", "opponent", "is_starter", "minutes", "rating_avg", "goals", "assists", "xg", "xa", "shots", "passes_completed", "passes_attempted", "touches"]].copy()
        out.columns = ["Match", "Date", "Opponent", "Starter", "Min", "Rating", "G", "A", "xG", "xA", "Shots", "Pass ✓", "Pass", "Touches"]
        st.dataframe(out.round(2), hide_index=True, width="stretch")
