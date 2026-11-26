"""Goal Analysis – where goals are struck from, where they go, and how they are built."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.data import STAGE_ORDER, goal_buildup
from core.zones import GM_ZONES, SHOT_ZONES

PATTERN_COLORS = {"Open play": viz.TEAM_A, "Set piece": viz.TEAM_B, "Counter-attack": viz.GREEN, "Penalty": viz.GOLD, "Own goal": viz.PINK}


def _filters(data):
    shots = data["shots"]
    shots = shots[~shots.is_shootout & ~shots.isowngoal]
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.6, 1.8, 1.4, 1.3, 1.6])
        stages = c1.multiselect("Stage", [s for s in STAGE_ORDER], default=STAGE_ORDER, key="ga_stage")
        teams = c2.multiselect("Shooting team (empty = all)", sorted(shots.team.unique()), key="ga_teams")
        pats = c3.multiselect("Pattern", ["Open play", "Set piece", "Counter-attack", "Penalty"], default=["Open play", "Set piece", "Counter-attack", "Penalty"], key="ga_pat")
        body = c4.multiselect("Body part", sorted(shots.shotType.dropna().unique()), default=sorted(shots.shotType.dropna().unique()), key="ga_body")
        mins = c5.slider("Minute", 0, 120, (0, 120), key="ga_min")
    f = shots[shots.stage.astype(str).isin(stages) & shots.pattern.isin(pats) & shots.shotType.isin(body)
              & (shots.minute_total >= mins[0]) & (shots.minute_total <= mins[1])]
    if teams:
        f = f[f.team.isin(teams)]
    gl = data["goals"]
    gl = gl[gl.stage.astype(str).isin(stages) & gl.pattern.isin(pats) & gl.shotType.isin(body)
            & (gl.minute_total >= mins[0]) & (gl.minute_total <= mins[1]) & ~gl.isowngoal]
    if teams:
        gl = gl[gl.scorer_team.isin(teams)]
    return f, gl


def render(data):
    st.title("⚽ Goal Analysis")
    st.caption("Where goals are struck from, where they end up in the net, and how the moves that create them are built. Shoot-outs and own goals are excluded from origin maps.")
    f, gl = _filters(data)
    if f.empty:
        st.warning("No shots for these filters.")
        return

    goals_f = f[f.is_goal]
    n_sh, n_g = len(f), len(goals_f)
    box = goals_f.zone.isin(["Six-yard box", "Central box", "Box – right side", "Box – left side"]).mean() * 100 if n_g else 0
    assisted = gl.assist_player.notna().mean() * 100 if len(gl) else 0
    ui.kpi_row([
        ("Goals", n_g, f"from {n_sh} shots", True),
        ("xG", f"{f.xg.sum():.1f}", f"goals − xG = {n_g - f.xg.sum():+.1f}"),
        ("Conversion", f"{n_g / max(n_sh, 1) * 100:.1f}%", f"{f.isontarget.mean() * 100:.0f}% on target"),
        ("Avg goal distance", f"{goals_f.distance_m.mean():.1f} m" if n_g else "–", f"shots avg {f.distance_m.mean():.1f} m"),
        ("Goals inside box", f"{box:.0f}%", "incl. six-yard box"),
        ("Assisted goals", f"{assisted:.0f}%", f"avg build-up {gl.buildup_passes.mean():.1f} passes" if len(gl) else ""),
    ])
    st.write("")

    t1, t2, t3, t4, t5 = st.tabs(["🎯 Strike Origin → Goal Mouth", "📐 Zones & Efficiency", "🧩 How Goals Are Built", "⏱️ Timing & Patterns", "🏅 Teams & Players"])
    with t1:
        _origin_destination(f)
    with t2:
        _zones(f)
    with t3:
        _buildup(data, gl)
    with t4:
        _timing(f, gl)
    with t5:
        _leaders(data, f, gl)


# --------------------------------------------------------------------------- #
def _origin_destination(f):
    goals_f = f[f.is_goal]
    left, right = st.columns([2.2, 1.3])
    with left:
        c1, c2, c3 = st.columns([1.6, 1.2, 1.2])
        mode = c1.radio("Show", ["Goals", "All shots", "Shot heat-map", "Goal heat-map"], horizontal=True, key="od_mode")
        half = c2.checkbox("Attacking half only", True, key="od_half")
        lines = c3.checkbox("Origin → goal lines", True, key="od_lines")
        fig = viz.pitch(height=560 if half else 470, half=half)
        if mode == "Goals":
            viz.add_shot_layer(fig, goals_f, lines=lines)
        elif mode == "All shots":
            viz.add_shot_layer(fig, f, lines=lines)
        elif mode == "Shot heat-map":
            viz.add_heat(fig, f.x_opta, f.y_opta, sigma=1.2)
        else:
            viz.add_heat(fig, goals_f.x_opta, goals_f.y_opta, sigma=1.6, bins=(30, 20))
            viz.add_shot_layer(fig, goals_f, lines=False)
        viz.attack_arrow(fig)
        ui.plot(fig, key="od_pitch")
        st.caption("All teams attack ▶. Marker size = xG; hover for scorer, minute, body part and distance. Gold lines connect the strike position with the point the ball crossed the goal line.")
    with right:
        ui.plot(viz.goalmouth(f[f.result.isin(["Goal", "Saved", "Hit post", "Off target"])], title="Where shots ended up (shooter's view)", height=300), key="od_gm")
        ui.plot(viz.goalmouth_zone_grid(f, title="Goals by goal-mouth zone", height=270), key="od_grid")

    ui.section("Origin → destination flow", "From the zone the shot was struck from (left) to the part of the goal it went into (right).")
    flow_on = st.radio("Flow of", ["Goals", "On-target shots"], horizontal=True, key="od_flow")
    d = goals_f if flow_on == "Goals" else f[f.result.isin(["Goal", "Saved", "Hit post"])]
    d = d[d.gm_zone.notna()]
    if d.empty:
        st.info("No data for the Sankey with the current filters.")
        return
    flows = d.groupby(["zone", "gm_zone"]).size().reset_index(name="n")
    src = [z for z in SHOT_ZONES if z in flows.zone.unique()]
    dst = [z for z in GM_ZONES if z in flows.gm_zone.unique()]
    nodes = src + dst
    idx = {n: i for i, n in enumerate(nodes)}
    pal = [viz.TEAM_A, viz.TEAM_B, viz.GREEN, viz.PINK, viz.PURPLE, viz.GOLD, viz.BLUE]
    zcol = {z: pal[i % len(pal)] for i, z in enumerate(src)}
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=nodes, pad=14, thickness=16, color=[zcol.get(n, "#64748b") for n in nodes], line=dict(color="#0b1220", width=0.5)),
        link=dict(source=[idx[z] for z in flows.zone], target=[idx[z] for z in flows.gm_zone], value=flows.n,
                  color=[viz.rgba(zcol[z], "88") for z in flows.zone],
                  hovertemplate="%{source.label} → %{target.label}<br>%{value}<extra></extra>")))
    ui.plot(viz.style(fig, height=430, legend=False), key="od_sankey")
    top = flows.sort_values("n", ascending=False).head(1).iloc[0]
    ui.insight(f"Most common route: strikes from the <b>{top.zone}</b> finishing in the <b>{top.gm_zone.lower()}</b> of the goal ({top.n} {flow_on.lower()}).")


# --------------------------------------------------------------------------- #
def _zones(f):
    z = f.groupby("zone").agg(Shots=("xg", "size"), OnTarget=("isontarget", "sum"), Goals=("is_goal", "sum"), xG=("xg", "sum")).reindex(SHOT_ZONES).dropna()
    z["Conversion %"] = (z.Goals / z.Shots * 100).round(1)
    z["Goals − xG"] = (z.Goals - z.xG).round(2)
    z["xG"] = z.xG.round(1)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = go.Figure()
        fig.add_bar(x=z.index, y=z.Shots, name="Shots", marker_color="#334155")
        fig.add_bar(x=z.index, y=z.OnTarget, name="On target", marker_color=viz.BLUE)
        fig.add_bar(x=z.index, y=z.Goals, name="Goals", marker_color=viz.GOLD)
        fig.update_layout(barmode="group")
        ui.plot(viz.style(fig, height=340, title="Shots, shots on target and goals by origin zone"), key="z_bar")
    with c2:
        st.dataframe(z.reset_index().rename(columns={"zone": "Zone"}), hide_index=True, width="stretch", height=300)
    c3, c4 = st.columns(2)
    with c3:
        bins = [0, 6, 11, 16, 22, 30, 60]
        lab = ["<6 m", "6–11 m", "11–16 m", "16–22 m", "22–30 m", "30 m+"]
        d = f.assign(db=pd.cut(f.distance_m, bins, labels=lab))
        g = d.groupby("db", observed=True).agg(shots=("xg", "size"), goals=("is_goal", "sum")).reset_index()
        g["conv"] = g.goals / g.shots * 100
        fig = go.Figure()
        fig.add_bar(x=g.db.astype(str), y=g.goals, name="Goals", marker_color=viz.GOLD)
        fig.add_scatter(x=g.db.astype(str), y=g.conv, name="Conversion %", yaxis="y2", mode="lines+markers", line=dict(color=viz.TEAM_A, width=3))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Conversion %"))
        ui.plot(viz.style(fig, height=330, title="Goals & conversion by shot distance"), key="z_dist")
    with c4:
        g = f.groupby("shotType").agg(shots=("xg", "size"), goals=("is_goal", "sum"), xg=("xg", "sum")).reset_index()
        fig = px.bar(g, x="shotType", y=["goals", "xg"], barmode="group", color_discrete_sequence=[viz.GOLD, viz.TEAM_A])
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        ui.plot(viz.style(fig, height=330, title="Goals vs xG by body part"), key="z_body")
    # xG calibration by situation
    g = f.groupby("situation").agg(shots=("xg", "size"), goals=("is_goal", "sum"), xg=("xg", "sum")).reset_index().sort_values("shots", ascending=False)
    g["xG / shot"] = (g.xg / g.shots).round(3)
    g["Goals / shot"] = (g.goals / g.shots).round(3)
    fig = px.bar(g, x="situation", y=["xg", "goals"], barmode="group", color_discrete_sequence=[viz.TEAM_A, viz.GOLD])
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    ui.plot(viz.style(fig, height=300, title="xG vs goals by situation of play"), key="z_sit")


# --------------------------------------------------------------------------- #
def _buildup(data, gl):
    if gl.empty:
        st.info("No goals for these filters.")
        return
    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    with c1:
        pc = gl.pattern.value_counts().reset_index()
        pc.columns = ["Pattern", "Goals"]
        fig = px.pie(pc, names="Pattern", values="Goals", hole=0.55, color="Pattern", color_discrete_map=PATTERN_COLORS)
        fig.update_traces(textinfo="label+percent", textfont_size=11)
        ui.plot(viz.style(fig, height=300, title="How goals are scored", legend=False), key="b_pie")
    with c2:
        op = gl[gl.buildup_passes.notna()]
        if op.empty:
            st.info("No linked build-ups.")
        else:
            fig = px.histogram(op, x="buildup_passes", nbins=20, color="pattern", color_discrete_map=PATTERN_COLORS)
            fig.update_layout(xaxis_title="Passes in the move before the shot", yaxis_title="Goals", bargap=0.08)
            ui.plot(viz.style(fig, height=300, title="Length of the build-up"), key="b_hist")
    with c3:
        s = gl.dropna(subset=["seq_start_x"])
        third = pd.cut(s.seq_start_x, [-1, 33.3, 66.6, 101], labels=["Own third", "Middle third", "Attacking third"])
        tc = third.value_counts().reindex(["Own third", "Middle third", "Attacking third"]).reset_index()
        tc.columns = ["Move started in", "Goals"]
        fig = px.bar(tc, x="Move started in", y="Goals", color="Move started in", color_discrete_sequence=[viz.BLUE, viz.GOLD, viz.GREEN])
        fig.update_layout(xaxis_title=None)
        ui.plot(viz.style(fig, height=300, title="Where the move began", legend=False), key="b_third")

    ui.section("Goal-move map", "Every goal's move on one pitch: dotted = where the move started → assist pass → strike. Colour = how the goal was scored.")
    cc1, cc2 = st.columns([3, 1.4])
    with cc1:
        fig = viz.pitch(height=560, half=False)
        for pat, sub in gl.groupby("pattern"):
            col = PATTERN_COLORS[pat]
            s = sub.dropna(subset=["seq_start_x"])
            if len(s):
                xs, ys = [], []
                for r in s.itertuples():
                    xs += [viz.tx(r.seq_start_x), viz.tx(r.x_opta), None]
                    ys += [viz.ty(r.seq_start_y), viz.ty(r.y_opta), None]
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=1, dash="dot"), opacity=0.45, showlegend=False, hoverinfo="skip"))
            a = sub.dropna(subset=["assist_x", "assist_end_x"])
            if len(a):
                viz._arrow_group(fig, viz.tx(a.assist_x), viz.ty(a.assist_y), viz.tx(a.assist_end_x), viz.ty(a.assist_end_y), col,
                                 f"{pat} · assist pass ({len(a)})", [f"<b>{r.assist_player}</b> → {r.player_name}<br>{int(r.minute)}' · {r.team}" for r in a.itertuples()],
                                 width=1.8, opacity=0.8)
            fig.add_trace(go.Scatter(x=viz.tx(sub.x_opta), y=viz.ty(sub.y_opta), mode="markers", name=f"{pat} · strike ({len(sub)})",
                                     marker=dict(symbol="star", size=11, color=col, line=dict(color="#0b1220", width=0.8)),
                                     text=[f"<b>{r.player_name}</b> ({r.team})<br>{int(r.minute)}' · xG {r.xg:.2f}<br>{r.zone}" for r in sub.itertuples()],
                                     hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="b_map")
    with cc2:
        a = gl[gl.assist_player.notna()]
        if len(a):
            a = a.assign(assist_third=pd.cut(a.assist_x, [-1, 33.3, 66.6, 101], labels=["own third", "middle third", "attacking third"]),
                         assist_dx=(a.assist_end_x - a.assist_x) * 1.05)
            wide = (a.assist_y.sub(50).abs() > 28).mean() * 100
            cross = ((a.assist_end_x - a.assist_x) > 0) & (a.assist_y.sub(50).abs() > 30)
            ui.kpi("Avg assist-pass length", f"{np.hypot((a.assist_end_x - a.assist_x) * 1.05, (a.assist_end_y - a.assist_y) * 0.68).mean():.0f} m", "assist → shooter")
            st.write("")
            ui.kpi("Assists from wide areas", f"{wide:.0f}%", "origin in outer 22% of the pitch width")
            st.write("")
            ui.kpi("Avg move duration", f"{gl.buildup_s.mean():.0f} s", f"median {gl.buildup_s.median():.0f} s")
            st.write("")
            ui.kpi("Direct goals (≤2 passes)", f"{(gl.buildup_passes <= 2).mean() * 100:.0f}%", "of goals with a linked move")

    ui.section("Goal gallery – replay any goal")
    gl2 = gl.sort_values(["stage", "match_key", "minute_total"])
    opts = {int(r.fotmob_shot_id): f"{r.match_key} · {int(r.minute)}' · {r.player_name} ({r.scorer_team} v {r.opponent if r.scorer_team == r.team else r.team}) · {r.pattern} · {0 if pd.isna(r.buildup_passes) else int(r.buildup_passes)} passes"
            for r in gl2.itertuples()}
    pick = st.selectbox("Choose a goal", list(opts), format_func=lambda k: opts[k], key="b_pick")
    g = gl2[gl2.fotmob_shot_id == pick].iloc[0]
    seq_ev = goal_buildup(data, g)
    c1, c2 = st.columns([2.4, 1.2])
    with c1:
        if seq_ev.empty:
            st.info("No on-ball sequence linked to this goal.")
        else:
            n = int((seq_ev.event_type == "pass").sum())
            step = st.slider("Reveal the move pass by pass", 1, max(n, 1), max(n, 1), key=f"b_step_{pick}") if n > 1 else n
            ui.plot(viz.sequence_detail(seq_ev, upto=None if step >= n else step, height=520), key=f"b_seq_{pick}_{step}")
    with c2:
        row = data["shots"][data["shots"].fotmob_shot_id == pick]
        ui.plot(viz.goalmouth(row, title="Where it went in", height=250), key=f"b_gm_{pick}")
        ui.kpi("Scorer", g.player_name, f"assist: {g.assist_player if isinstance(g.assist_player, str) else '–'}", True)
        st.write("")
        ui.kpi("Strike", f"{g.distance_m:.0f} m · {g.zone}", f"xG {g.xg:.2f} · {g.shotType} · {g.gm_zone}")


# --------------------------------------------------------------------------- #
def _timing(f, gl):
    c1, c2 = st.columns(2)
    with c1:
        bands = pd.cut(f[f.is_goal].minute_total, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"])
        d = f[f.is_goal].assign(band=bands).groupby(["band", "pattern"], observed=True).size().reset_index(name="Goals")
        fig = px.bar(d, x="band", y="Goals", color="pattern", color_discrete_map=PATTERN_COLORS)
        fig.update_layout(xaxis_title="Minute band", yaxis_title="Goals")
        ui.plot(viz.style(fig, height=340, title="Goals by minute band"), key="t_band")
    with c2:
        bands = pd.cut(f.minute_total, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"])
        d = f.assign(band=bands).groupby("band", observed=True).agg(xg=("xg", "sum"), goals=("is_goal", "sum"), shots=("xg", "size")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=d.band.astype(str), y=d.xg, name="xG", marker_color=viz.TEAM_A)
        fig.add_bar(x=d.band.astype(str), y=d.goals, name="Goals", marker_color=viz.GOLD)
        fig.update_layout(barmode="group")
        ui.plot(viz.style(fig, height=340, title="xG vs goals by minute band"), key="t_xg")
    c3, c4 = st.columns(2)
    with c3:
        g = f.groupby("pattern").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).reset_index()
        g["Conversion %"] = (g.Goals / g.Shots * 100).round(1)
        g["xG"] = g.xG.round(1)
        st.dataframe(g, hide_index=True, width="stretch")
    with c4:
        stg = f.groupby("stage", observed=True).agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).reset_index()
        stg["xG"] = stg.xG.round(1)
        st.dataframe(stg, hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
def _leaders(data, f, gl):
    c1, c2 = st.columns(2)
    with c1:
        p = f.groupby(["player_name", "team"]).agg(Goals=("is_goal", "sum"), xG=("xg", "sum"), Shots=("xg", "size")).reset_index()
        p["Goals − xG"] = (p.Goals - p.xG).round(2)
        p["xG"] = p.xG.round(2)
        top = p.sort_values(["Goals", "xG"], ascending=False).head(15)
        fig = go.Figure()
        fig.add_bar(y=top.player_name[::-1], x=top.Goals[::-1], orientation="h", name="Goals", marker_color=viz.GOLD)
        fig.add_bar(y=top.player_name[::-1], x=top.xG[::-1], orientation="h", name="xG", marker_color=viz.TEAM_A)
        fig.update_layout(barmode="group")
        ui.plot(viz.style(fig, height=520, title="Top scorers – goals vs xG"), key="l_scorers")
    with c2:
        a = gl[gl.assist_player.notna()].groupby("assist_player").size().sort_values(ascending=False).head(15)
        if a.empty:
            st.info("No assisted goals for the current filters (e.g. penalties are unassisted).")
        else:
            fig = px.bar(pd.DataFrame({"Assists": a.values[::-1], "Player": a.index[::-1]}), x="Assists", y="Player", orientation="h",
                         color_discrete_sequence=[viz.GREEN])
            fig.update_layout(xaxis_title="Assists (linked to goals)", yaxis_title=None)
            ui.plot(viz.style(fig, height=520, title="Top creators (assist pass before a goal)", legend=False), key="l_assists")
    t = f.groupby("team").agg(Goals=("is_goal", "sum"), xG=("xg", "sum"), Shots=("xg", "size")).reset_index()
    t["Goals − xG"] = (t.Goals - t.xG).round(2)
    fig = px.scatter(t, x="xG", y="Goals", text="team", size="Shots", color="Goals − xG", color_continuous_scale=["#f87171", "#334155", "#22d3a6"], color_continuous_midpoint=0)
    mx = max(t.xG.max(), t.Goals.max()) + 1
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color=viz.ref(), dash="dash"))
    fig.update_traces(textposition="top center", textfont_size=9)
    ui.plot(viz.style(fig, height=520, title="Finishing: teams above the line out-scored their xG", legend=False), key="l_team")
