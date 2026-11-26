"""Pitch Studio – interactive, pitch-first exploration of every event in the data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import ui, viz

PRESETS = {  # name -> (x0, x1, y0, y1) in Opta 0-100; y low = attacker's right
    "Custom (sliders / drag a box on the pitch)": (66.7, 100, 0, 100),
    "Zone 14": (70, 84.3, 35, 65),
    "Penalty box": (84.3, 100, 20.4, 79.6),
    "Six-yard box": (94.8, 100, 36.5, 63.5),
    "Right half-space (final third)": (66.7, 100, 20.4, 36.5),
    "Left half-space (final third)": (66.7, 100, 63.5, 79.6),
    "Right wing (final third)": (66.7, 100, 0, 20.4),
    "Left wing (final third)": (66.7, 100, 79.6, 100),
    "Final third": (66.7, 100, 0, 100),
    "Middle third": (33.3, 66.7, 0, 100),
    "Own third (build-up)": (0, 33.3, 0, 100),
    "Central corridor (whole pitch)": (0, 100, 36.5, 63.5),
}
EVENT_KINDS = ["Passes starting in region", "Passes ending in region (completed)", "Entries into region (completed)",
               "Shots from region", "Ball wins in region", "Dribbles in region"]


def _scope(data):
    ev = data["ev"]
    m = data["matches"]
    c1, c2, c3 = st.columns([1.1, 1.6, 2.4])
    kind = c1.selectbox("Scope", ["Whole tournament", "One team", "One match"], key="ps_scope")
    team = None
    mk = None
    if kind == "One team":
        teams = sorted(ev.team.unique())
        team = c2.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="ps_team")
    elif kind == "One match":
        labels = m.sort_values("kickoff_utc").label.tolist()
        lab = c2.selectbox("Match", labels, index=len(labels) - 1, key="ps_match")
        mk = m[m.label == lab].match_key.iloc[0]
        teams = ["Both teams", m[m.label == lab].home_team.iloc[0], m[m.label == lab].away_team.iloc[0]]
        sel = c3.selectbox("Team", teams, key="ps_mteam")
        team = None if sel == "Both teams" else sel
    e = ev[ev.period_ord < 5]
    if mk:
        e = e[e.match_key == mk]
    if team:
        e = e[e.team == team]
    return e, team, mk


def render(data):
    st.title("🧭 Pitch Studio")
    st.caption("Pitch-first exploration of all 160 k events. Every map is in the team's own attacking frame (attacking ▶). "
               "Pick a scope, then choose a tool.")
    e, team, mk = _scope(data)
    tabs = st.tabs(["🔲 Zone explorer", "🌀 Pass-flow field", "📡 Pass sonars", "🛤️ Channels & Zone 14", "🧩 Formation & territory", "⚡ Transitions"])
    with tabs[0]:
        _zone_explorer(data, e, team, mk)
    with tabs[1]:
        _flow(e)
    with tabs[2]:
        _sonars(e)
    with tabs[3]:
        _channels(e, data)
    with tabs[4]:
        _formation(data)
    with tabs[5]:
        _transitions(data, team, mk)


# --------------------------------------------------------------------------- #
def _zone_explorer(data, e, team, mk):
    st.markdown("Define a region – use a **preset**, the **sliders**, or **drag a box on the pitch** – and inspect everything that happens there.")
    c1, c2 = st.columns([1.5, 1.5])
    preset = c1.selectbox("Region preset", list(PRESETS), key="ps_preset")
    kind = c2.selectbox("Event type", EVENT_KINDS, key="ps_kind")
    x0, x1, y0, y1 = PRESETS[preset]
    s1, s2 = st.columns(2)
    xr = s1.slider("Length (x, % of pitch)", 0, 100, (int(x0), int(x1)), key=f"ps_x_{preset}")
    yr = s2.slider("Width (y, % of pitch) – low = attacker's right", 0, 100, (int(y0), int(y1)), key=f"ps_y_{preset}")
    c3, c4, c5 = st.columns(3)
    mode = c3.selectbox("Colour passes", viz.PASS_COLOR_MODES, index=5, key="ps_mode")
    use_box = c4.checkbox("Use box selected on the pitch", True, key="ps_usebox")
    maxn = c5.slider("Max arrows drawn", 100, 1000, 450, 50, key="ps_max")

    # selection from the chart (previous run) overrides sliders
    sel_key = "ps_chart"
    box = None
    try:
        state = st.session_state.get(sel_key)
        if use_box and state and state.get("selection", {}).get("box"):
            b = state["selection"]["box"][0]
            bx, by = sorted(b["x"]), sorted(b["y"])
            box = (max(0, bx[0] / viz.L * 100), min(100, bx[1] / viz.L * 100), max(0, by[0] / viz.W * 100), min(100, by[1] / viz.W * 100))
    except Exception:
        box = None
    X0, X1, Y0, Y1 = box if box else (xr[0], xr[1], yr[0], yr[1])

    inx = lambda x: (x >= X0) & (x <= X1)
    iny = lambda y: (y >= Y0) & (y <= Y1)
    P = e[(e.event_type == "pass") & e.end_x.notna()]
    shots = data["shots"]
    shots = shots[~shots.is_shootout & ~shots.isowngoal]
    if mk:
        shots = shots[shots.match_key == mk]
    if team:
        shots = shots[shots.team == team]

    fig = viz.pitch(height=600)
    sel = None
    if kind == "Passes starting in region":
        sel = P[inx(P.x) & iny(P.y)]
    elif kind == "Passes ending in region (completed)":
        sel = P[P.ok & inx(P.end_x) & iny(P.end_y)]
    elif kind == "Entries into region (completed)":
        sel = P[P.ok & inx(P.end_x) & iny(P.end_y) & ~(inx(P.x) & iny(P.y))]
    if sel is not None:
        viz.add_pass_layer(fig, sel, mode=mode, width=1.6, opacity=0.75, max_passes=maxn)
    elif kind == "Shots from region":
        ss = shots[inx(shots.x_opta) & iny(shots.y_opta)]
        viz.add_shot_layer(fig, ss, lines=True)
    elif kind == "Ball wins in region":
        w = e[e.event_type.isin(["tackle", "interception", "recovery"]) & e.ok & inx(e.x) & iny(e.y)]
        cmap = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN}
        viz.add_heat(fig, w.x, w.y, sigma=1.3, opacity=0.5)
        for k, sub in w.groupby("event_type"):
            fig.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{k.title()} ({len(sub)})",
                                     marker=dict(size=7, color=cmap[k], opacity=0.8, line=dict(color="#0b1220", width=0.4)),
                                     text=[f"{r.player_name} ({r.team}) · {int(r.minute)}'" for r in sub.itertuples()], hovertemplate="%{text}<extra></extra>"))
    else:
        d = e[(e.event_type == "dribble") & inx(e.x) & iny(e.y)]
        viz.add_heat(fig, d.x, d.y, sigma=1.3, opacity=0.5)
        for ok, col, nm in ((True, viz.GREEN, "Successful"), (False, viz.RED, "Failed")):
            sub = d[d.ok == ok]
            fig.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{nm} ({len(sub)})",
                                     marker=dict(size=8, color=col, opacity=0.8), text=[f"{r.player_name} · {int(r.minute)}'" for r in sub.itertuples()],
                                     hovertemplate="%{text}<extra></extra>"))
    viz.add_region(fig, X0, X1, Y0, Y1, label=f"{X0:.0f}–{X1:.0f} × {Y0:.0f}–{Y1:.0f}")
    viz.attack_arrow(fig)
    fig.update_layout(dragmode="select")
    try:
        st.plotly_chart(ui.tidy(fig), width="stretch", config={"displayModeBar": False}, on_select="rerun", selection_mode="box", key=sel_key)
    except TypeError:
        ui.plot(fig, key=sel_key)

    # ---- stats --------------------------------------------------------------
    if sel is not None:
        n = len(sel)
        if n == 0:
            st.info("No events in this region.")
            return
        sq_ids = sel.seq_id[sel.seq_id >= 0].unique()
        sq = data["seqs"][data["seqs"].seq_id.isin(sq_ids)]
        ui.kpi_row([
            ("Passes", f"{n:,}", f"{sel.ok.mean() * 100:.0f}% completed", True),
            ("xT added", f"{sel.xt.sum():.2f}", f"{sel.xt.mean():+.3f} per completed pass"),
            ("Avg length", f"{sel.pass_len.mean():.0f} m", f"{(sel.pass_dir == 'Forward').mean() * 100:.0f}% forward"),
            ("Key passes / assists", f"{int(sel.is_key_pass.sum())} / {int(sel.is_assist.sum())}", ""),
            ("Sequences that shot", f"{sq.ends_in_shot.mean() * 100:.0f}%" if len(sq) else "–", f"{int(sq.shot_goal.sum())} goals · {len(sq)} sequences"),
        ])
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Top passers**")
            t = sel.groupby("player_name").agg(Passes=("ok", "size"), xT=("xt", "sum")).sort_values("Passes", ascending=False).head(10).round(2)
            st.dataframe(t.reset_index().rename(columns={"player_name": "Player"}), hide_index=True, width="stretch")
        with b:
            st.markdown("**Top receivers**")
            t = sel[sel.recipient.notna()].groupby("recipient").size().sort_values(ascending=False).head(10)
            st.dataframe(t.reset_index().rename(columns={"recipient": "Player", 0: "Passes"}), hide_index=True, width="stretch")
        with c:
            st.markdown("**By team**")
            t = sel.groupby("team").agg(Passes=("ok", "size"), xT=("xt", "sum")).sort_values("Passes", ascending=False).head(10).round(2)
            st.dataframe(t.reset_index().rename(columns={"team": "Team"}), hide_index=True, width="stretch")
        st.download_button("⬇️ Download these passes (CSV)", sel[["match_key", "team", "player_name", "recipient", "minute", "x", "y", "end_x", "end_y", "ok", "pass_len", "xt"]].to_csv(index=False).encode(),
                           "wc2026_zone_passes.csv", "text/csv")
    elif kind == "Shots from region":
        ss = shots[inx(shots.x_opta) & iny(shots.y_opta)]
        ui.kpi_row([("Shots", len(ss), f"{ss.isontarget.mean() * 100:.0f}% on target" if len(ss) else "", True), ("Goals", int(ss.is_goal.sum()), f"xG {ss.xg.sum():.1f}"),
                    ("Conversion", f"{ss.is_goal.mean() * 100:.1f}%" if len(ss) else "–", ""), ("Avg distance", f"{ss.distance_m.mean():.1f} m" if len(ss) else "–", "")])
    st.caption("Tip: drag a rectangle on the pitch (box-select) to set the region directly; clear it by double-clicking the pitch.")


# --------------------------------------------------------------------------- #
def _flow(e):
    c1, c2, c3 = st.columns(3)
    grid = c1.selectbox("Grid", ["12 × 8", "10 × 6", "16 × 10"], key="pf_grid")
    color_by = c2.selectbox("Arrow colour", ["Volume", "Average xT per pass", "Completion %"], key="pf_color")
    only_ok = c3.checkbox("Completed passes only", True, key="pf_ok")
    nx, ny = [int(v) for v in grid.split(" × ")]
    p = e[(e.event_type == "pass") & e.end_x.notna()]
    if only_ok:
        p = p[p.ok]
    fig = viz.pitch(height=580)
    viz.flow_field(fig, p, nx=nx, ny=ny, color_by=color_by, min_n=max(3, int(len(p) / (nx * ny) * 0.12)))
    viz.attack_arrow(fig)
    a, b = st.columns([2.2, 1])
    with a:
        ui.plot(fig, key="pf_fig")
        st.caption("Each arrow is the average pass vector from that cell; length grows with volume. Shows how the ball is routinely moved – up the wings, through the middle, or recycled backwards.")
    with b:
        value = st.selectbox("Positional-zone grid shows", ["Share of passes", "Average xT per pass", "Completion %"], key="pf_value")
        ui.plot(viz.zone_matrix(p, value=value, height=360), key="pf_zone")
        st.caption("5 channels × 4 lines (Juego-de-Posición style): wings, half-spaces and centre.")


# --------------------------------------------------------------------------- #
def _sonars(e):
    p = e[(e.event_type == "pass") & e.end_x.notna()]
    mode = st.radio("Sonar for", ["All passes", "By pitch third", "Players (top 8 by passes)"], horizontal=True, key="so_mode")
    if mode == "All passes":
        c1, c2 = st.columns(2)
        with c1:
            ui.plot(viz.sonar(p, "All passes", height=440), key="so_all")
        with c2:
            ui.plot(viz.sonar(p[p.ok], "Completed passes", height=440, color=viz.GREEN), key="so_ok")
    elif mode == "By pitch third":
        cols = st.columns(3)
        for col, (nm, lo, hi, c) in zip(cols, [("Own third", 0, 33.3, viz.BLUE), ("Middle third", 33.3, 66.7, viz.TEAM_A), ("Final third", 66.7, 100.1, viz.TEAM_B)]):
            with col:
                ui.plot(viz.sonar(p[(p.x >= lo) & (p.x < hi)], f"{nm} ({((p.x >= lo) & (p.x < hi)).sum():,})", height=360, color=c), key=f"so_{nm}")
    else:
        top = p.groupby("player_name").size().sort_values(ascending=False).head(8).index.tolist()
        fig = make_subplots(rows=2, cols=4, specs=[[{"type": "polar"}] * 4] * 2, subplot_titles=[viz.short_name(n) for n in top])
        for i, n in enumerate(top):
            s = viz.sonar(p[p.player_name == n]).data[0]
            s.marker.showscale = False
            fig.add_trace(s, row=i // 4 + 1, col=i % 4 + 1)
        fig.update_polars(angularaxis=dict(rotation=0, direction="counterclockwise", showticklabels=False, gridcolor="rgba(255,255,255,0.1)"),
                          radialaxis=dict(showticklabels=False, gridcolor="rgba(255,255,255,0.1)"), bgcolor="rgba(255,255,255,0.03)")
        ui.plot(viz.style(fig, height=620, legend=False), key="so_players")
        st.caption("Bars point in the passing direction (right = towards goal); length = number of passes; colour = average length.")


# --------------------------------------------------------------------------- #
def _channels(e, data):
    p = e[(e.event_type == "pass") & e.end_x.notna() & e.ok]
    final = p[(p.end_x >= 66.7) & (p.x < 66.7)]
    st.markdown("Final-third entries by channel, Zone 14 and box entries. Counts use completed passes.")
    fig = viz.pitch(height=560)
    for (nm, lo, hi), col in zip(viz.CHANNELS, ["#60a5fa", "#a78bfa", "#fbbf24", "#a78bfa", "#60a5fa"]):
        n = int(((final.end_y >= lo) & (final.end_y < hi) | ((hi == 100) & (final.end_y == 100))).sum())
        fig.add_shape(type="rect", x0=viz.tx(66.7), x1=viz.tx(100), y0=viz.ty(lo), y1=viz.ty(hi), fillcolor=viz.rgba(col, "22"), line=dict(color=col, width=1.2, dash="dot"), layer="above")
        fig.add_annotation(x=viz.tx(83), y=viz.ty((lo + hi) / 2), text=f"<b>{nm}</b><br>{n} entries", showarrow=False, font=dict(size=11, color="#fff"))
    viz.add_region(fig, 70, 84.3, 35, 65, color=viz.GOLD, label="Zone 14")
    z14 = p[(p.end_x >= 70) & (p.end_x <= 84.3) & p.end_y.between(35, 65)]
    viz.add_pass_layer(fig, final.sample(min(len(final), 250), random_state=2) if len(final) else final, mode="By direction", width=1.1, opacity=0.5)
    viz.attack_arrow(fig)
    a, b = st.columns([2.2, 1])
    with a:
        ui.plot(fig, key="ch_fig")
    with b:
        box = p[(p.end_x >= 84.3) & p.end_y.between(20.4, 79.6) & ~((p.x >= 84.3) & p.y.between(20.4, 79.6))]
        ui.kpi("Final-third entries", f"{len(final):,}", f"{len(final) / max(len(p), 1) * 100:.1f}% of completed passes", True)
        st.write("")
        ui.kpi("Passes into Zone 14", f"{len(z14):,}", f"avg xT {z14.xt.mean():+.3f}" if len(z14) else "")
        st.write("")
        ui.kpi("Passes into the box", f"{len(box):,}", f"avg xT {box.xt.mean():+.3f}" if len(box) else "")
        st.write("")
        half = final[final.end_y.between(20.4, 36.5) | final.end_y.between(63.5, 79.6)]
        ui.kpi("Via half-spaces", f"{len(half) / max(len(final), 1) * 100:.0f}%", "of final-third entries")
    # team comparison (tournament)
    ev = data["ev"][data["ev"].period_ord < 5]
    allp = ev[(ev.event_type == "pass") & ev.ok & ev.end_x.notna()]
    z = allp[(allp.end_x >= 70) & (allp.end_x <= 84.3) & allp.end_y.between(35, 65)].groupby("team").size()
    hs = allp[(allp.end_x >= 66.7) & (allp.x < 66.7) & (allp.end_y.between(20.4, 36.5) | allp.end_y.between(63.5, 79.6))].groupby("team").size()
    bx = allp[(allp.end_x >= 84.3) & allp.end_y.between(20.4, 79.6) & ~((allp.x >= 84.3) & allp.y.between(20.4, 79.6))].groupby("team").size()
    nm = ev.groupby("team").match_key.nunique()
    tbl = pd.DataFrame({"Zone 14 / match": z / nm, "Half-space entries / match": hs / nm, "Box entries / match": bx / nm}).dropna().round(1).sort_values("Box entries / match", ascending=False)
    st.markdown("**Teams – chance-zone access per match**")
    st.dataframe(tbl.reset_index().rename(columns={"team": "Team"}), hide_index=True, width="stretch", height=300)


# --------------------------------------------------------------------------- #
def _formation(data):
    m, heat, ev = data["matches"], data["heat"], data["ev"]
    labels = m.sort_values("kickoff_utc").label.tolist()
    st.session_state.setdefault("fm_match", labels[-1])
    lab = st.selectbox("Match", labels, key="fm_match")
    mr = m[m.label == lab].iloc[0]
    mk, home, away = mr.match_key, mr.home_team, mr.away_team
    src = st.radio("Position source", ["All on-ball & off-ball presence (tracking heat points)", "In possession (pass origins)", "Out of possession (defensive actions)"], horizontal=True, key="fm_src")
    pos = {}
    for t in (home, away):
        if src.startswith("All"):
            h = heat[(heat.match_key == mk) & (heat.team == t) & (heat.is_starter == True)]
            g = h.groupby(["player_name", "position_group"]).agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size")).reset_index()
        else:
            et = ev[(ev.match_key == mk) & (ev.team == t)]
            et = et[et.event_type == "pass"] if src.startswith("In") else et[et.event_type.isin(["tackle", "interception", "recovery", "clearance"])]
            g = et.groupby("player_name").agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size")).reset_index()
            g = g[g.n >= 4]
            g["position_group"] = ""
        pos[t] = g
    fig = viz.pitch(height=620)
    viz.label_teams(fig, home, away)
    a, b = pos[home], pos[away]
    share = None
    if len(a) >= 3 and len(b) >= 3:
        share = viz.voronoi_control(fig, a[["x", "y"]].to_numpy(), b[["x", "y"]].to_numpy())
    for t, g, col, flip in ((home, a, viz.TEAM_A, False), (away, b, viz.TEAM_B, True)):
        fig.add_trace(go.Scatter(x=viz.tx(g.x, flip), y=viz.ty(g.y, flip), mode="markers+text", text=[viz.short_name(n) for n in g.player_name], textposition="bottom center",
                                 textfont=dict(size=10, color="#fff"), name=t, marker=dict(size=np.clip(10 + g.n / g.n.max() * 14, 10, 24), color=col, line=dict(color="#fff", width=1.4)),
                                 hovertext=[f"<b>{n}</b><br>{int(k)} touches/points" for n, k in zip(g.player_name, g.n)], hoverinfo="text"))
    viz.attack_arrow(fig)
    c1, c2 = st.columns([3, 1])
    with c1:
        ui.plot(fig, key="fm_fig")
    with c2:
        form = heat[(heat.match_key == mk)].groupby("team").formation.first()
        ui.kpi(home, form.get(home, "–"), "formation", True)
        st.write("")
        ui.kpi(away, form.get(away, "–"), "formation")
        st.write("")
        if share is not None:
            ui.kpi("Territory (nearest-player)", f"{share:.0f}% – {100 - share:.0f}%", f"{home} – {away}")
        for t, g in ((home, a), (away, b)):
            if len(g):
                st.write("")
                ui.kpi(f"{t} – avg depth", f"{g.x.mean():.0f}", f"width spread {g.y.std():.0f}")
        st.caption("Shaded area shows which team's average player is nearest to each point of the pitch.")


# --------------------------------------------------------------------------- #
def _transitions(data, team, mk):
    t = data["trans"]
    if mk:
        t = t[t.match_key == mk]
    if team:
        t = t[t.team == team]
    c1, c2 = st.columns(3)[:2]
    min_x = c1.slider("Ball won at least this far up the pitch (x)", 0, 90, 50, key="tr_x")
    what = c2.radio("Show", ["Sequences ending in a shot", "All transitions"], horizontal=True, key="tr_what")
    t = t[t.win_x >= min_x]
    shown = t[t.ends_in_shot] if what.startswith("Sequences") else t
    ui.kpi_row([
        ("Ball wins → new sequence (≤ 8 s)", f"{len(t):,}", f"won above x={min_x}", True),
        ("Ended in a shot", f"{t.ends_in_shot.mean() * 100:.1f}%" if len(t) else "–", f"{int(t.ends_in_shot.sum())} shots"),
        ("Goals", int(t.shot_goal.sum()), f"xG {t.shot_xg.sum():.1f}"),
        ("Avg time to shot", f"{shown.duration_s.mean():.1f} s" if len(shown) else "–", "sequence duration"),
    ])
    st.write("")
    a, b = st.columns([2.4, 1.2])
    with a:
        fig = viz.pitch(height=560)
        cmap = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN}
        for k, sub in shown.groupby("win_type"):
            s = sub.head(500)
            viz._arrow_group(fig, viz.tx(s.win_x), viz.ty(s.win_y), viz.tx(s.end_x), viz.ty(s.end_y), cmap[k], f"{k.title()} → {'shot' if what.startswith('Seq') else 'end of move'} ({len(sub)})",
                             [f"<b>{r.win_player}</b> wins ball ({r.win_type}) → {r.team}<br>{int(r.minute)}' · {int(r.n_passes)} passes · {r.end_reason}" for r in s.itertuples()],
                             width=1.5, opacity=0.7)
        g = shown[shown.shot_goal]
        if len(g):
            fig.add_trace(go.Scatter(x=viz.tx(g.end_x), y=viz.ty(g.end_y), mode="markers", name=f"Goals ({len(g)})",
                                     marker=dict(symbol="star", size=16, color=viz.GOLD, line=dict(color="#0b1220", width=1)),
                                     text=[f"{r.shot_player} · {r.team} · {int(r.minute)}'" for r in g.itertuples()], hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="tr_fig")
    with b:
        tt = t.groupby("team").agg(Wins=("seq_id", "size"), Shots=("ends_in_shot", "sum"), Goals=("shot_goal", "sum"), xG=("shot_xg", "sum")).reset_index()
        tt["Shot %"] = (tt.Shots / tt.Wins * 100).round(1)
        tt["xG"] = tt.xG.round(2)
        st.markdown("**Teams – transition threat**")
        st.dataframe(tt.sort_values(["Goals", "xG"], ascending=False).head(20).rename(columns={"team": "Team"}), hide_index=True, width="stretch", height=520)
