"""Match Centre – full detail analysis of one match."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import ui, viz
from core.data import STAGE_ORDER, goal_buildup

END_ORDER = ["Goal", "Shot (no goal)", "Lost possession", "Turnover", "Stoppage", "Gap", "Period end"]
PERIOD_LABELS = {"All": None, "1st half": [1], "2nd half": [2], "Extra time": [3, 4]}


def _select_match(data):
    m = data["matches"]
    st.session_state.setdefault("mc_stage", "Final")
    c1, c2, c3 = st.columns([1.1, 1.3, 3])
    stage = c1.selectbox("Stage", ["All"] + [s for s in STAGE_ORDER if s in set(m.stage.astype(str))], key="mc_stage")
    f = m if stage == "All" else m[m.stage.astype(str) == stage]
    teams = sorted(set(f.home_team) | set(f.away_team))
    team = c2.selectbox("Team", ["All teams"] + teams, key="mc_team")
    if team != "All teams":
        f = f[(f.home_team == team) | (f.away_team == team)]
    f = f.sort_values("kickoff_utc")
    labels = f.label.tolist()
    label = c3.selectbox("Match", labels, key="mc_match")
    return f[f.label == label].iloc[0]


def render(data):
    st.title("🏟️ Match Centre")
    m = _select_match(data)
    mk, home, away = m.match_key, m.home_team, m.away_team
    ui.scoreboard(m)

    shots = data["shots"][data["shots"].match_key == mk]
    ev = data["ev"][data["ev"].match_key == mk]
    seqs = data["seqs"][data["seqs"].match_key == mk]
    goals = data["goals"][data["goals"].match_key == mk].sort_values("minute_total")
    tm = data["tm"][data["tm"].match_key == mk].set_index("team")
    pm = data["pm"][data["pm"].match_key == mk]

    tabs = st.tabs(["📋 Summary", "🔀 Passing Sequences", "🎯 Shots & Goal Mouth", "⚽ Goal Anatomy", "🕸️ Pass Network & Heat", "👕 Lineups & Ratings"])
    with tabs[0]:
        _summary(m, shots, goals, tm, home, away)
    with tabs[1]:
        _sequences(data, m, ev, seqs, shots)
    with tabs[2]:
        _shots(m, shots)
    with tabs[3]:
        _goal_anatomy(data, m, goals)
    with tabs[4]:
        _network(m, ev)
    with tabs[5]:
        _lineups(m, pm)


# --------------------------------------------------------------------------- #
def _summary(m, shots, goals, tm, home, away):
    sh = shots[~shots.is_shootout]
    hxg, axg = sh[sh.team == home].xg.sum(), sh[sh.team == away].xg.sum()
    c = st.columns(4)
    with c[0]:
        ui.kpi("xG", f"{hxg:.2f} – {axg:.2f}", f"{home} vs {away}", True)
    with c[1]:
        ui.kpi("Shots (on target)", f"{(sh.team == home).sum()} ({sh[(sh.team == home)].isontarget.sum()}) – {(sh.team == away).sum()} ({sh[(sh.team == away)].isontarget.sum()})")
    with c[2]:
        pos = [tm.loc[t, "possession_pct"] if t in tm.index else np.nan for t in (home, away)]
        ui.kpi("Possession", f"{pos[0]:.0f}% – {pos[1]:.0f}%")
    with c[3]:
        big = [tm.loc[t, "big_chances"] if t in tm.index else np.nan for t in (home, away)]
        ui.kpi("Big chances", f"{big[0]:.0f} – {big[1]:.0f}")
    st.write("")

    left, right = st.columns([1, 1.25])
    with left:
        ui.section("Goals")
        if goals.empty:
            st.info("No goals in open play / extra time in this match.")
        for r in goals.itertuples():
            ast = f"assist: {r.assist_player}" if isinstance(r.assist_player, str) else ("own goal" if r.isowngoal else "unassisted")
            pill = {"Open play": "cyan", "Set piece": "org", "Counter-attack": "green", "Penalty": "gold", "Own goal": "gold"}[r.pattern]
            side = "◀" if r.scorer_team == m.away_team else "▶"
            st.markdown(
                f'<div class="goalline"><span class="min">{int(r.minute)}\'{("+" + str(int(r.minute_added))) if pd.notna(r.minute_added) and r.minute_added > 0 else ""}</span>'
                f'<div><b>{r.player_name}</b> <span class="sub">({r.scorer_team}) {side}</span><br>'
                f'<span class="sub">{ast} · xG {r.xg:.2f} · {r.distance_m:.0f} m · {r.shotType}</span></div>'
                f'<span style="margin-left:auto"><span class="pill {pill}">{r.pattern}</span></span></div>',
                unsafe_allow_html=True)
        pens = shots[shots.is_shootout].sort_values("minute")
        if len(pens):
            ui.section("Penalty shoot-out")
            for r in pens.itertuples():
                icon = "✅" if r.is_goal else "❌"
                st.markdown(f'<div class="goalline"><span class="min">{icon}</span><div><b>{r.player_name}</b> '
                            f'<span class="sub">({r.team}) · {r.result}</span></div></div>', unsafe_allow_html=True)
    with right:
        rows = []
        spec = [("Possession %", "possession_pct"), ("Expected goals (xG)", "xg"), ("Total shots", "total_shots"),
                ("Shots on target", "shots_on_target"), ("Big chances", "big_chances"), ("Corners", "corners"),
                ("Passes", "fm_passes"), ("Accurate passes", "fm_accurate_passes"), ("Touches in opp. box", "fm_touches_in_opposition_box"),
                ("Successful dribbles", "fm_successful_dribbles"), ("Tackles", "fm_tackles"), ("Interceptions", "fm_interceptions"),
                ("Clearances", "fm_clearances"), ("Duels won", "fm_duels_won"), ("Fouls", "fouls"), ("Yellow cards", "yellow_cards"),
                ("Offsides", "offsides"), ("Keeper saves", "fm_keeper_saves")]
        for lbl, col in spec:
            if col in tm.columns and home in tm.index and away in tm.index:
                h, a = tm.loc[home, col], tm.loc[away, col]
                if pd.notna(h) and pd.notna(a):
                    rows.append((lbl, float(h), float(a)))
        ui.plot(viz.stat_bars(rows, home, away), key="mc_statbars")
    ui.plot(viz.xg_race(sh, home, away), key="mc_xgrace")


# --------------------------------------------------------------------------- #
def _sequences(data, m, ev, seqs, shots):
    home, away = m.home_team, m.away_team
    ui.section("Passing sequences on the pitch",
               "A sequence is a chain of consecutive on-ball actions by one team that ends with a shot, a lost ball, a turnover or a stoppage. "
               "Home attacks ▶ (right), away attacks ◀ (left).")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.8, 1.6])
        team_sel = c1.selectbox("Team", ["Both", home, away], key="sq_team")
        per = c2.selectbox("Period", list(PERIOD_LABELS), key="sq_period")
        max_min = int(max(95, ev.minute.max() if len(ev) else 95))
        mins = c3.slider("Sequence start minute", 0, max_min, (0, max_min), key="sq_minutes")
        view = c4.radio("View", ["All sequences", "Sequence explorer"], horizontal=True, key="sq_view")
        c5, c6, c7, c8 = st.columns([1.2, 2, 1.6, 1.4])
        min_passes = c5.slider("Min passes", 1, 15, 4, key="sq_minpasses")
        ends = c6.multiselect("Sequence ends with", END_ORDER[:5], default=END_ORDER[:5], key="sq_ends")
        thirds = c7.multiselect("Starts in", ["Defensive third", "Middle third", "Attacking third"],
                                default=["Defensive third", "Middle third", "Attacking third"], key="sq_thirds")
        mode = c8.selectbox("Colour passes", viz.PASS_COLOR_MODES, key="sq_mode") if view == "All sequences" else None

    f = seqs.copy()
    if team_sel != "Both":
        f = f[f.team == team_sel]
    if PERIOD_LABELS[per]:
        f = f[f.period_ord.isin(PERIOD_LABELS[per])]
    f = f[(f.minute >= mins[0]) & (f.minute <= mins[1]) & (f.n_passes >= min_passes)
          & f.end_reason.isin(ends) & f.third_start.astype(str).isin(thirds)]

    if f.empty:
        st.warning("No sequences match these filters – relax the filters above.")
        return

    # ---- KPI strip ----------------------------------------------------------
    k = st.columns(5)
    with k[0]:
        ui.kpi("Sequences", len(f), f"{f.n_passes.sum()} passes")
    with k[1]:
        ui.kpi("Avg passes / seq", f"{f.n_passes.mean():.1f}", f"longest: {int(f.n_passes.max())}")
    with k[2]:
        ui.kpi("End in shot", f"{f.ends_in_shot.mean() * 100:.0f}%", f"{int(f.ends_in_shot.sum())} shots · {int((f.end_reason == 'Goal').sum())} goals")
    with k[3]:
        ui.kpi("Avg progression", f"{f.progress_m.mean():+.0f} m", "towards goal")
    with k[4]:
        ui.kpi("Avg duration", f"{f.duration_s.mean():.0f} s", f"max {f.duration_s.max():.0f} s")
    st.write("")

    if view == "All sequences":
        _all_sequences(ev, f, shots, m, team_sel, mode, mins)
    else:
        _sequence_explorer(ev, f, m)


def _all_sequences(ev, f, shots, m, team_sel, mode, mins):
    home, away = m.home_team, m.away_team
    col_pitch, col_side = st.columns([3.2, 1.35])
    with col_pitch:
        o1, o2, o3 = st.columns(3)
        overlay = o1.checkbox("Overlay shots & goals", True, key="sq_overlay")
        heat = o2.checkbox("Touch heat-map underlay", False, key="sq_heat")
        width = o3.slider("Line width", 1.0, 4.0, 2.0, 0.5, key="sq_width")
        fig = viz.pitch(height=620)
        viz.label_teams(fig, home, away)
        teams = [home, away] if team_sel == "Both" else [team_sel]
        offset = 0
        for t in teams:
            flip = (t == away) and team_sel == "Both"
            ids = f[f.team == t].seq_id
            p = ev[ev.seq_id.isin(ids) & (ev.event_type == "pass")]
            if heat:
                tev = ev[(ev.team == t) & ev.event_type.isin(["pass", "touch", "dribble"]) & (ev.minute >= mins[0]) & (ev.minute <= mins[1])]
                viz.add_heat(fig, tev.x, tev.y, flip=flip, opacity=0.55)
            prefix = f"{t[:3].upper()} · " if team_sel == "Both" else ""
            viz.add_pass_layer(fig, p, mode=mode, flip=flip, width=width, label_prefix=prefix, offset=offset)
            offset += int(ids.nunique())
            if overlay:
                s = shots[(shots.team == t) & ~shots.is_shootout & (shots.minute >= mins[0]) & (shots.minute <= mins[1] + 1)]
                viz.add_shot_layer(fig, s, flip=flip, lines=True, name_prefix=prefix)
        if team_sel == "Both":
            fig.update_layout(legend=dict(y=1.06))
        viz.attack_arrow(fig, flip=(team_sel == away))
        ui.plot(fig, key="sq_all_fig")
        st.caption("Hover an arrow to see passer → receiver, distance and direction. Gold lines = goals travelling from the shot origin to where the ball crossed the goal line.")

    with col_side:
        ui.section("Longest & most dangerous")
        t = f.sort_values(["shot_goal", "ends_in_shot", "n_passes"], ascending=False).head(12).copy()
        t["Minute"] = t.minute.astype(int).astype(str) + "'"
        t["Team"] = t.team
        t["Passes"] = t.n_passes
        t["Ends"] = t.end_reason
        t["xG"] = t.shot_xg.round(2)
        st.dataframe(t[["Minute", "Team", "Passes", "Ends", "xG"]], hide_index=True, width="stretch", height=470)
        end_counts = f.end_reason.value_counts().reindex(END_ORDER).dropna()
        import plotly.express as px
        fig2 = px.bar(end_counts[::-1], orientation="h", color=end_counts[::-1].index,
                      color_discrete_map={"Goal": viz.GOLD, "Shot (no goal)": viz.BLUE, "Lost possession": viz.RED,
                                          "Turnover": viz.PINK, "Stoppage": viz.SLATE, "Gap": "#64748b", "Period end": "#475569"})
        fig2.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
        ui.plot(viz.style(fig2, height=210, title="How sequences end", legend=False), key="sq_end_bar")


def _sequence_explorer(ev, f, m):
    home, away = m.home_team, m.away_team
    f = f.sort_values(["shot_goal", "ends_in_shot", "n_passes"], ascending=False)

    def lab(r):
        tag = "⚽ GOAL" if r.shot_goal else ("🎯 shot" if r.ends_in_shot else r.end_reason.lower())
        return f"{r.team} · {int(r.minute)}' · {int(r.n_passes)} passes · {tag}"

    options = {int(r.seq_id): lab(r) for r in f.itertuples()}
    c1, c2 = st.columns([2, 1.4])
    sid = c1.selectbox("Choose a sequence", list(options), format_func=lambda k: options[k], key="sq_pick")
    seq_ev = ev[ev.seq_id == sid]
    passes = seq_ev[(seq_ev.event_type == "pass") & seq_ev.end_x.notna()]
    n = len(passes)
    step = c2.slider("Reveal passes (animate by dragging)", 1, max(n, 1), max(n, 1), key=f"sq_step_{sid}") if n > 1 else n
    team = seq_ev.team.iloc[0]
    flip = False
    left, right = st.columns([3, 1.5])
    with left:
        full = step >= n
        fig = viz.sequence_detail(seq_ev, flip=flip, upto=None if full else step, height=600,
                                  title=f"{team} – {int(seq_ev.minute.iloc[0])}' · {n} passes")
        ui.plot(fig, key=f"sq_detail_{sid}_{step}")
    with right:
        row = f[f.seq_id == sid].iloc[0]
        ui.kpi("Result", row.end_reason, f"{row.duration_s:.0f} s · {row.progress_m:+.0f} m progress", row.shot_goal)
        st.write("")
        tbl = passes.copy()
        tbl["#"] = range(1, len(tbl) + 1)
        tbl["From"] = tbl.player_name
        tbl["To"] = tbl.recipient
        tbl["Dist (m)"] = tbl.pass_len.round(0)
        tbl["Dir"] = tbl.pass_dir
        tbl["✓"] = np.where(tbl.ok, "✔", "✘")
        st.dataframe(tbl[["#", "From", "To", "Dist (m)", "Dir", "✓"]], hide_index=True, width="stretch", height=420)
        shot = seq_ev[seq_ev.event_type == "shot"]
        if len(shot):
            s = shot.iloc[0]
            st.markdown(f"**Finish:** {s.player_name} · xG {0 if pd.isna(s.xg) else s.xg:.2f} · {s.shot_type} · {s.situation}")


# --------------------------------------------------------------------------- #
def _shots(m, shots):
    home, away = m.home_team, m.away_team
    sh = shots[~shots.is_shootout]
    ui.section("Shot map – where they strike from and where they go",
               "Marker size = xG. Lines run from the shot origin to the point where the ball crossed the goal line. Home attacks ▶, away attacks ◀.")
    c1, c2, c3 = st.columns(3)
    show_off = c1.checkbox("Show off-target & blocked", True, key="sh_off")
    lines = c2.checkbox("Show shot → goal lines", True, key="sh_lines")
    team_sel = c3.selectbox("Team", ["Both", home, away], key="sh_team")
    fig = viz.pitch(height=600)
    viz.label_teams(fig, home, away)
    for t, col in ((home, viz.TEAM_A), (away, viz.TEAM_B)):
        if team_sel in ("Both", t):
            viz.add_shot_layer(fig, sh[sh.team == t], flip=(t == away and team_sel == "Both"), lines=lines,
                               team_color=col, name_prefix=f"{t[:3].upper()} · ", show_off=show_off)
    viz.attack_arrow(fig, flip=(team_sel == away))
    ui.plot(fig, key="sh_map")

    g1, g2 = st.columns(2)
    for col, t in ((g1, home), (g2, away)):
        with col:
            ui.plot(viz.goalmouth(sh[sh.team == t], title=f"{t} – goal-mouth placement (shooter's view)"), key=f"gm_{t}")
    ui.section("Shot list")
    tbl = sh.sort_values("minute_total")[["minute", "team", "player_name", "result", "xg", "xgot", "shotType", "situation", "zone", "distance_m", "gm_zone"]].copy()
    tbl.columns = ["Min", "Team", "Player", "Result", "xG", "xGOT", "Body part", "Situation", "Origin zone", "Dist (m)", "Goal-mouth zone"]
    tbl["xG"] = tbl["xG"].round(2)
    tbl["xGOT"] = tbl["xGOT"].round(2)
    tbl["Dist (m)"] = tbl["Dist (m)"].round(0)
    st.dataframe(tbl, hide_index=True, width="stretch", height=320)


# --------------------------------------------------------------------------- #
def _goal_anatomy(data, m, goals):
    ui.section("Goal anatomy – the build-up, the strike and the finish",
               "For every goal: the passing move that created it (numbered, cool → warm), where the shot was struck from and where it went in the goal.")
    if goals.empty:
        st.info("No goals in regulation / extra time in this match.")
        return
    for i, g in enumerate(goals.itertuples()):
        gr = goals.iloc[i]
        title = f"{int(g.minute)}' · {g.player_name} ({g.scorer_team}) – {g.pattern}" + (f" · assist {g.assist_player}" if isinstance(g.assist_player, str) else "")
        with st.expander(title, expanded=(i == 0)):
            seq_ev = goal_buildup(data, gr)
            c1, c2 = st.columns([2.4, 1.2])
            with c1:
                if seq_ev.empty:
                    st.info("No on-ball sequence linked for this goal (e.g. own goal).")
                    fig = viz.pitch(height=480, half=True)
                    viz.add_shot_layer(fig, data["shots"][data["shots"].fotmob_shot_id == g.fotmob_shot_id], lines=True)
                else:
                    n = int((seq_ev.event_type == "pass").sum())
                    step = st.slider("Reveal the move pass by pass", 1, max(n, 1), max(n, 1), key=f"ga_step_{g.fotmob_shot_id}") if n > 1 else n
                    fig = viz.sequence_detail(seq_ev, upto=None if step >= n else step, height=520)
                ui.plot(fig, key=f"ga_fig_{g.fotmob_shot_id}")
            with c2:
                sh_row = data["shots"][data["shots"].fotmob_shot_id == g.fotmob_shot_id]
                ui.plot(viz.goalmouth(sh_row, title="Where it went in", height=250), key=f"ga_gm_{g.fotmob_shot_id}")
                facts = [("Origin zone", g.zone), ("Distance", f"{g.distance_m:.0f} m"), ("Body part", g.shotType), ("xG / xGOT", f"{g.xg:.2f} / {0 if pd.isna(g.xgot) else g.xgot:.2f}"),
                         ("Goal-mouth zone", g.gm_zone if isinstance(g.gm_zone, str) else "–"),
                         ("Passes in move", "–" if pd.isna(g.buildup_passes) else int(g.buildup_passes)),
                         ("Move duration", "–" if pd.isna(g.buildup_s) else f"{g.buildup_s:.0f} s")]
                st.dataframe(pd.DataFrame(facts, columns=["Metric", "Value"]).astype(str), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
def _network(m, ev):
    home, away = m.home_team, m.away_team
    ui.section("Pass networks & touch heat", "Nodes = average position of a player (size = involvement). Lines = completed passes between a pair of players.")
    c1, c2 = st.columns(2)
    minp = c1.slider("Minimum passes between a pair", 1, 15, 4, key="net_min")
    period = c2.selectbox("Period", list(PERIOD_LABELS), key="net_period")
    e = ev
    if PERIOD_LABELS[period]:
        e = ev[ev.period_ord.isin(PERIOD_LABELS[period])]
    cols = st.columns(2)
    for col, t, color in ((cols[0], home, viz.TEAM_A), (cols[1], away, viz.TEAM_B)):
        with col:
            ui.plot(viz.pass_network(e[e.team == t], min_passes=minp, color=color, title=f"{t} – pass network", height=470), key=f"net_{t}")
    ui.section("Where each team had the ball (touch heat)")
    cols = st.columns(2)
    for col, t, color in ((cols[0], home, viz.TEAM_A), (cols[1], away, viz.TEAM_B)):
        with col:
            fig = viz.pitch(height=400, title=f"{t} – on-ball activity")
            te = e[(e.team == t) & e.event_type.isin(["pass", "touch", "dribble", "shot"])]
            viz.add_heat(fig, te.x, te.y)
            viz.attack_arrow(fig)
            ui.plot(fig, key=f"heat_{t}")
    ui.section("Most frequent passing combinations")
    p = e[(e.event_type == "pass") & e.ok & e.recipient.notna()]
    combo = p.groupby(["team", "player_name", "recipient"]).size().reset_index(name="Completed passes").sort_values("Completed passes", ascending=False).head(15)
    combo.columns = ["Team", "From", "To", "Completed passes"]
    st.dataframe(combo, hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
def _lineups(m, pm):
    st.caption("Ratings are the average of FotMob and SofaScore where both exist.")
    cols = st.columns(2)
    for col, t in ((cols[0], m.home_team), (cols[1], m.away_team)):
        with col:
            d = pm[pm.team == t].copy()
            form = d.formation.dropna().iloc[0] if d.formation.notna().any() else "–"
            st.markdown(f"#### {t} <span class='pill cyan'>{form}</span>", unsafe_allow_html=True)
            d = d.sort_values(["is_starter", "minutes"], ascending=False)
            d["Role"] = np.where(d.is_starter, "XI", "Sub")
            out = d[["shirt_number", "player_name", "position_group", "Role", "minutes", "rating_avg", "goals", "assists", "xg", "shots", "passes_completed", "passes_attempted", "touches"]].copy()
            out.columns = ["#", "Player", "Pos", "Role", "Min", "Rating", "G", "A", "xG", "Sh", "Pass ✓", "Pass", "Touches"]
            out["#"] = out["#"].fillna(0).astype(int)
            out["xG"] = out["xG"].round(2)
            st.dataframe(out, hide_index=True, width="stretch", height=560,
                         column_config={"Rating": st.column_config.ProgressColumn("Rating", min_value=5, max_value=10, format="%.1f")})
