"""Set pieces: corners (delivery & outcome), free kicks, penalties & shoot-outs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

OUT_COLORS = {"Goal": viz.GOLD, "Shot": viz.TEAM_B, "No shot": viz.TEAM_A, "Cleared / intercepted": "#64748b"}


def render(data):
    st.title("🚩 Set Pieces")
    t1, t2, t3 = st.tabs(["🚩 Corners", "🎯 Free kicks", "🥅 Penalties & shoot-outs"])
    with t1:
        _corners(data)
    with t2:
        _free_kicks(data)
    with t3:
        _penalties(data)


def _corners(data):
    c = data["corners"]
    with st.container(border=True):
        a, b, d, e = st.columns([1.6, 1.2, 1.6, 1.4])
        teams = a.multiselect("Taking team (empty = all)", sorted(c.team.unique()), key="co_team")
        side = b.selectbox("Corner side", ["Both", "Left corner", "Right corner"], key="co_side")
        outs = d.multiselect("Outcome", list(OUT_COLORS), default=list(OUT_COLORS), key="co_out")
        delivery = e.selectbox("Delivery", ["All", "Crosses into box", "Short / edge of box"], key="co_del")
    f = c.copy()
    if teams:
        f = f[f.team.isin(teams)]
    if side != "Both":
        f = f[f.side == side]
    if delivery == "Crosses into box":
        f = f[f.target != "Short / edge of box"]
    elif delivery == "Short / edge of box":
        f = f[f.target == "Short / edge of box"]
    f = f[f.outcome_lbl.isin(outs)]
    if f.empty:
        st.warning("No corners for these filters.")
        return
    base = c[c.team.isin(teams)] if teams else c
    ui.kpi_row([
        ("Corners", f"{len(f):,}", f"{len(base):,} in scope", True),
        ("Led to a shot (≤12 s)", f"{f.led_to_shot.mean() * 100:.0f}%", f"{int(f.led_to_shot.sum())} shots"),
        ("Goals", int(f.shot_goal.sum()), f"{f.shot_goal.mean() * 100:.1f}% of corners"),
        ("xG per corner", f"{f.shot_xg.fillna(0).sum() / len(f):.3f}", f"total {f.shot_xg.sum():.1f}"),
        ("First contact lost", f"{(~f.ok).mean() * 100:.0f}%", "cleared / intercepted"),
    ])
    st.write("")
    a, b = st.columns([2.3, 1.2])
    with a:
        mode = st.radio("Map", ["Delivery arrows", "Landing heat-map"], horizontal=True, key="co_map")
        fig = viz.pitch(height=560, half=True)
        # draw all corners on the same attacking half (mirror the left corners onto the same side only visually when asked)
        if mode == "Landing heat-map":
            viz.add_heat(fig, f.end_x, f.end_y, sigma=1.1, bins=(40, 26))
            viz.add_region(fig, 94.8, 100, 36.5, 63.5, color=viz.GOLD, label="Six-yard box")
        else:
            for o, col in OUT_COLORS.items():
                s = f[f.outcome_lbl == o]
                if s.empty:
                    continue
                hov = [f"<b>{r.player_name}</b> ({r.team})<br>{int(r.minute)}' · {r.side} · {r.target}<br>{r.outcome_lbl}"
                       + (f" – {r.shot_player} xG {r.shot_xg:.2f}" if r.led_to_shot and pd.notna(r.shot_xg) else "") for r in s.itertuples()]
                viz._arrow_group(fig, viz.tx(s.x), viz.ty(s.y), viz.tx(s.end_x), viz.ty(s.end_y), col, f"{o} ({len(s)})", hov, width=1.5 if o != "Goal" else 3, opacity=0.65 if o != "Goal" else 1)
            g = f[f.shot_goal & f.shot_x.notna()]
            if len(g):
                fig.add_trace(go.Scatter(x=viz.tx(g.shot_x), y=viz.ty(g.shot_y), mode="markers", name="Goal scored from", marker=dict(symbol="star", size=16, color=viz.GOLD, line=dict(color="#0b1220", width=1)),
                                         text=[f"{r.shot_player} · {r.shot_body}" for r in g.itertuples()], hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="co_fig")
        st.caption("Corners from both sides are shown in the same attacking half (y low = attacker's right). Outcome = first shot by the taking team within 12 s.")
    with b:
        z = f.groupby("target").agg(Corners=("ok", "size"), Shot_pct=("led_to_shot", "mean"), Goals=("shot_goal", "sum"), xG=("shot_xg", "sum")).reset_index()
        z["Shot_pct"] = (z.Shot_pct * 100).round(0)
        z["xG"] = z.xG.round(2)
        z.columns = ["Delivery target", "Corners", "Shot %", "Goals", "xG"]
        st.markdown("**By delivery target**")
        st.dataframe(z.sort_values("Corners", ascending=False), hide_index=True, width="stretch")
        tk = f.groupby("player_name").agg(Corners=("ok", "size"), Shot_pct=("led_to_shot", "mean"), xG=("shot_xg", "sum")).reset_index().sort_values("Corners", ascending=False).head(8)
        tk["Shot_pct"] = (tk.Shot_pct * 100).round(0)
        tk["xG"] = tk.xG.round(2)
        tk.columns = ["Taker", "Corners", "Shot %", "xG"]
        st.markdown("**Main takers**")
        st.dataframe(tk, hide_index=True, width="stretch")
    tm = base.groupby("team").agg(Corners=("ok", "size"), Shots=("led_to_shot", "sum"), Goals=("shot_goal", "sum"), xG=("shot_xg", "sum")).reset_index()
    tm["Shot %"] = (tm.Shots / tm.Corners * 100).round(1)
    tm["xG / corner"] = (tm.xG / tm.Corners).round(3)
    fig = px.scatter(tm, x="Corners", y="xG / corner", size="Goals", text="team", color="Shot %", color_continuous_scale="Tealgrn")
    fig.update_traces(textposition="top center", textfont_size=9)
    ui.plot(viz.style(fig, height=420, title="Corner volume vs quality by team", legend=False), key="co_team_sc")


def _free_kicks(data):
    s = data["shots"]
    fk = s[(s.situation == "FreeKick") & ~s.is_shootout]
    ui.kpi_row([("Direct free-kick shots", len(fk), f"{fk.is_goal.sum()} goals", True), ("Conversion", f"{fk.is_goal.mean() * 100:.1f}%", f"xG {fk.xg.sum():.1f}"),
                ("On target", f"{fk.isontarget.mean() * 100:.0f}%", ""), ("Avg distance", f"{fk.distance_m.mean():.1f} m", "")])
    st.write("")
    a, b = st.columns([2.2, 1.2])
    with a:
        fig = viz.pitch(height=520, half=True)
        viz.add_shot_layer(fig, fk, lines=True)
        viz.attack_arrow(fig)
        ui.plot(fig, key="fk_fig")
    with b:
        ui.plot(viz.goalmouth(fk, title="Where free kicks went", height=300), key="fk_gm")
        t = fk.sort_values(["is_goal", "xg"], ascending=False).head(10)[["player_name", "team", "minute", "result", "xg", "distance_m"]]
        t.columns = ["Taker", "Team", "Min", "Result", "xG", "Dist (m)"]
        st.dataframe(t.round(2), hide_index=True, width="stretch")
    th = s[(s.situation.isin(["SetPiece", "ThrowInSetPiece", "FromCorner"])) & ~s.is_shootout]
    g = th.groupby("situation").agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).reset_index()
    g["xG / shot"] = (g.xG / g.Shots).round(3)
    st.markdown("**Other set-piece shots (second phase, throw-in routines, corners)**")
    st.dataframe(g.round(2), hide_index=True, width="stretch")


def _penalties(data):
    s = data["shots"]
    pk = s[s.situation == "Penalty"]
    play, so = pk[~pk.is_shootout], pk[pk.is_shootout]
    c1, c2 = st.columns(2)
    with c1:
        ui.kpi_row([("In-play penalties", f"{int(play.is_goal.sum())}/{len(play)}", f"{play.is_goal.mean() * 100:.0f}% scored", True), ("Shoot-out kicks", f"{int(so.is_goal.sum())}/{len(so)}", f"{so.is_goal.mean() * 100:.0f}% scored")])
    with c2:
        ui.kpi_row([("Top corner", pk[pk.is_goal].gm_zone.mode().iloc[0] if pk.is_goal.any() else "–", "most common scoring zone"),
                    ("Centre-goal share", f"{(pk.gm_zone.isin(['Mid centre', 'Centre', 'High centre', 'Low centre'])).mean() * 100:.0f}%", "of kicks")])
    st.write("")
    which = st.radio("Show", ["All penalties", "In-play only", "Shoot-outs only"], horizontal=True, key="pk_which")
    d = {"All penalties": pk, "In-play only": play, "Shoot-outs only": so}[which]
    a, b = st.columns([1.4, 1])
    with a:
        ui.plot(viz.goalmouth(d, title=f"Penalty placement – shooter's view ({len(d)} kicks)", height=380), key="pk_gm")
    with b:
        ui.plot(viz.goalmouth_zone_grid(d, title="Scoring zones", height=380), key="pk_grid")
    foot = d.groupby("shotType").agg(Kicks=("xg", "size"), Goals=("is_goal", "sum")).reset_index()
    foot["Scored %"] = (foot.Goals / foot.Kicks * 100).round(0)
    t = d.sort_values(["stage", "match_key", "minute"])[["match_key", "team", "player_name", "shotType", "minute", "result", "gm_zone", "is_shootout"]].copy()
    t.columns = ["Match", "Team", "Taker", "Foot", "Min", "Result", "Goal-mouth zone", "Shoot-out"]
    c1, c2 = st.columns([1, 2.2])
    with c1:
        st.dataframe(foot.rename(columns={"shotType": "Foot"}), hide_index=True, width="stretch")
    with c2:
        st.dataframe(t, hide_index=True, width="stretch", height=300)
