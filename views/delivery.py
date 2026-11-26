"""Delivery Maps – crosses, cutbacks, long balls and switches of play."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from views.pitch_common import scope

TYPES = {
    "Crosses": "Wide delivery from the final third into the penalty area",
    "Cutbacks": "Passes from near the byline back into the central area",
    "Long balls": "Passes of 35 m or more, played forward",
    "Switches of play": "Passes of 30 m+ that cross the width of the pitch",
}


def classify(p: pd.DataFrame, kind: str, include_corners: bool = False) -> pd.DataFrame:
    p = p[(p.event_type == "pass") & p.end_x.notna()]
    corner = (p.x >= 98.5) & ((p.y <= 2) | (p.y >= 98))
    if kind == "Crosses":
        m = (p.x >= 66.7) & ((p.y <= 22) | (p.y >= 78)) & (p.end_x >= 78) & p.end_y.between(25, 75) & ((p.end_y - p.y).abs() >= 12)
        if not include_corners:
            m &= ~corner
    elif kind == "Cutbacks":
        m = (p.x >= 88) & ((p.y <= 30) | (p.y >= 70)) & (p.end_x <= p.x - 3) & (p.end_x >= 72) & p.end_y.between(28, 72) & ~corner
    elif kind == "Long balls":
        m = (p.pass_len >= 35) & (p.pass_dir == "Forward")
    else:
        m = ((p.end_y - p.y).abs() * 0.68 >= 28) & (p.pass_len >= 30) & (((p.y < 40) & (p.end_y > 60)) | ((p.y > 60) & (p.end_y < 40)))
    return p[m]


def _target(d: pd.DataFrame) -> pd.Series:
    yrel = np.where(d.y <= 50, d.end_y, 100 - d.end_y)
    return pd.Series(np.select(
        [(d.end_x >= 94.8) & (yrel >= 36.5) & (yrel < 50), (d.end_x >= 94.8) & (yrel >= 50) & (yrel <= 63.5), (d.end_x >= 84.3) & (yrel >= 36.5) & (yrel <= 63.5),
         (d.end_x >= 84.3) & (yrel < 36.5), (d.end_x >= 84.3) & (yrel > 63.5), d.end_x >= 70],
        ["Six-yard – near post", "Six-yard – far post", "Penalty-spot zone", "Near-side box", "Far-side box", "Edge of box / D"], default="Other third"), index=d.index)


def render(data):
    st.title("🎯 Delivery Maps")
    st.caption("Crosses, cutbacks, long balls and switches of play drawn as arrows, with landing heat-maps, who delivers, who receives and how often they lead to shots.")
    e, label, meta = scope(data, "dv")
    c1, c2, c3, c4 = st.columns([1.5, 1.2, 1.2, 1.2])
    kind = c1.selectbox("Delivery type", list(TYPES), key="dv_kind")
    outcome = c2.radio("Outcome", ["All", "Completed", "Failed"], horizontal=True, key="dv_out")
    side = c3.selectbox("Side", ["Both", "Right side (y low)", "Left side (y high)"], key="dv_side")
    corners = c4.checkbox("Include corners", False, key="dv_corn") if kind == "Crosses" else False
    st.caption(TYPES[kind])
    d = classify(e, kind, corners)
    if outcome == "Completed":
        d = d[d.ok]
    elif outcome == "Failed":
        d = d[~d.ok]
    if side.startswith("Right"):
        d = d[d.y < 50]
    elif side.startswith("Left"):
        d = d[d.y >= 50]
    seq = data["seqs"].set_index("seq_id")
    d = d.assign(seq_shot=d.seq_id.map(seq.ends_in_shot).fillna(False).astype(bool), seq_goal=d.seq_id.map(seq.shot_goal).fillna(False).astype(bool))
    comp = d.ok.mean() * 100 if len(d) else 0
    ui.kpi_row([("Deliveries", f"{len(d):,}", label, True), ("Completion", f"{comp:.0f}%", f"{int(d.ok.sum())} found a teammate"),
                ("Key passes / assists", f"{int(d.is_key_pass.sum())} / {int(d.is_assist.sum())}", ""),
                ("Move ended in a shot", f"{d.seq_shot.mean() * 100:.0f}%" if len(d) else "–", f"{int(d.seq_goal.sum())} goals"), ("Avg length", f"{d.pass_len.mean():.0f} m" if len(d) else "–", "")])
    st.write("")
    if d.empty:
        st.info("No deliveries match these filters.")
        return
    t1, t2, t3 = st.tabs(["🗺️ Map", "👤 Deliverers & targets", "🏆 Team comparison"])
    with t1:
        o1, o2, o3 = st.columns(3)
        heat = o1.checkbox("Landing heat-map", True, key="dv_heat")
        origin = o2.checkbox("Origin heat-map", False, key="dv_origin")
        mode = o3.selectbox("Colour", ["Outcome + impact", "Side", "By player"], key="dv_mode")
        fig = viz.pitch(height=600, title=f"{label} – {kind.lower()} ({len(d)})")
        if heat:
            viz.add_heat(fig, d.end_x, d.end_y, sigma=1.2, opacity=0.5)
        if origin:
            viz.add_heat(fig, d.x, d.y, sigma=1.2, opacity=0.35, colorscale=[[0, "rgba(167,139,250,0)"], [0.4, "rgba(167,139,250,0.35)"], [1, "rgba(244,114,182,0.8)"]])
        if mode == "Outcome + impact":
            groups = [("Goal sequence", viz.GOLD, d[d.seq_goal], 3.2), ("Led to shot", viz.TEAM_B, d[d.seq_shot & ~d.seq_goal], 2.2), ("Completed", viz.GREEN, d[d.ok & ~d.seq_shot], 1.5), ("Failed", viz.RED, d[~d.ok & ~d.seq_shot], 1.3)]
            for lbl, colr, sub, w in groups:
                if len(sub):
                    sub = sub if len(sub) <= 700 else sub.sample(700, random_state=1)
                    viz._arrow_group(fig, viz.tx(sub.x), viz.ty(sub.y), viz.tx(sub.end_x), viz.ty(sub.end_y), colr, f"{lbl} ({len(sub)})", viz._pass_hover(sub), width=w, opacity=0.85)
        elif mode == "Side":
            for lbl, colr, sub in (("Right side", viz.TEAM_A, d[d.y < 50]), ("Left side", viz.TEAM_B, d[d.y >= 50])):
                if len(sub):
                    viz._arrow_group(fig, viz.tx(sub.x), viz.ty(sub.y), viz.tx(sub.end_x), viz.ty(sub.end_y), colr, f"{lbl} ({len(sub)})", viz._pass_hover(sub), width=1.6, opacity=0.8)
        else:
            viz.add_pass_layer(fig, d, mode="By player", width=1.8, max_passes=700)
        viz.attack_arrow(fig)
        ui.plot(fig, key="dv_map")
        st.caption("Gold = the move ended in a goal, orange = in a shot. Hover for passer → receiver, distance and xT.")
    with t2:
        a, b = st.columns(2)
        with a:
            g = d.groupby("player_name").agg(Attempts=("ok", "size"), Completed=("ok", "sum"), KeyP=("is_key_pass", "sum"), Assists=("is_assist", "sum"), Shots=("seq_shot", "sum")).reset_index()
            g["Comp %"] = (g.Completed / g.Attempts * 100).round(0)
            st.markdown("**Top deliverers**")
            st.dataframe(g.sort_values("Attempts", ascending=False).head(12).rename(columns={"player_name": "Player", "KeyP": "Key passes"}), hide_index=True, width="stretch")
        with b:
            r = d[d.ok & d.recipient.notna()].groupby("recipient").agg(Received=("ok", "size"), Shots=("seq_shot", "sum")).sort_values("Received", ascending=False).head(12).reset_index()
            st.markdown("**Top targets (completed)**")
            st.dataframe(r.rename(columns={"recipient": "Player"}), hide_index=True, width="stretch")
        if kind in ("Crosses", "Cutbacks"):
            z = d.assign(target=_target(d)).groupby("target").agg(Deliveries=("ok", "size"), Completed=("ok", "mean"), Shot=("seq_shot", "mean"), Goals=("seq_goal", "sum")).reset_index()
            z["Completed"] = (z.Completed * 100).round(0); z["Shot"] = (z.Shot * 100).round(0)
            st.markdown("**Where deliveries land** (near post = side the ball starts from)")
            st.dataframe(z.rename(columns={"target": "Landing zone", "Completed": "Completed %", "Shot": "Move → shot %"}), hide_index=True, width="stretch")
    with t3:
        ev = data["ev"][data["ev"].period_ord < 5]
        allc = classify(ev, kind, corners)
        allc = allc.assign(seq_shot=allc.seq_id.map(seq.ends_in_shot).fillna(False).astype(bool))
        nm = ev.groupby("team").match_key.nunique()
        t = allc.groupby("team").agg(Total=("ok", "size"), Comp=("ok", "mean"), Shot=("seq_shot", "mean"), Key=("is_key_pass", "sum")).reset_index()
        t["Per match"] = t.team.map(nm).rdiv(t.Total)
        t["Comp"] = t.Comp * 100; t["Shot"] = t.Shot * 100
        fig = px.scatter(t, x="Per match", y="Comp", text="team", size="Total", color="Shot", color_continuous_scale="Tealgrn")
        fig.update_traces(textposition="top center", textfont_size=9)
        fig.update_xaxes(title=f"{kind} per match"); fig.update_yaxes(title="Completion %")
        ui.plot(viz.style(fig, height=500, title=f"{kind}: volume vs accuracy (colour = moves ending in a shot %)", legend=False), key="dv_team_sc")
        st.dataframe(t.round(1).sort_values("Total", ascending=False).rename(columns={"team": "Team", "Comp": "Completion %", "Shot": "Move → shot %", "Key": "Key passes"}), hide_index=True, width="stretch", height=320)
