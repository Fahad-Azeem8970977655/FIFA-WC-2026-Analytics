"""Defensive Atlas – pressing, ball-win zones, duel success, opponents' attacks against a team."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

KINDS = {"Tackles": "tackle", "Interceptions": "interception", "Recoveries": "recovery", "Clearances": "clearance", "Aerial duels": "aerial"}
COL = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN, "clearance": viz.GOLD, "aerial": viz.PURPLE}


def render(data):
    ev, shots = data["ev"], data["shots"]
    ev = ev[ev.period_ord < 5]
    st.title("🧱 Defensive Atlas")
    st.caption("Where a team wins the ball, where it defends, how its duels go and where opponents attack it from.")
    c1, c2 = st.columns([1.3, 2])
    teams = sorted(ev.team.unique())
    team = c1.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="da_team")
    mats = sorted(ev[ev.team == team].match_key.unique())
    pick = c2.selectbox("Matches", ["All matches"] + mats, key="da_match")
    own = ev[ev.team == team]
    opp = ev[ev.opponent == team]
    sh_against = shots[(shots.opponent == team) & ~shots.is_shootout & ~shots.isowngoal]
    if pick != "All matches":
        own, opp, sh_against = own[own.match_key == pick], opp[opp.match_key == pick], sh_against[sh_against.match_key == pick]
    d = own[own.event_type.isin(KINDS.values())]
    wins = own[own.event_type.isin(["tackle", "interception", "recovery"]) & own.ok]
    line = own[own.event_type.isin(["tackle", "interception", "clearance"])].x.median()
    ui.kpi_row([("Ball wins", f"{len(wins):,}", f"{(wins.x >= 66.7).mean() * 100:.0f}% in final third", True), ("Defensive line", f"{line:.0f}", "median x of def. actions"),
                ("Tackle win %", f"{own[own.event_type == 'tackle'].ok.mean() * 100:.0f}%", f"{(own.event_type == 'tackle').sum()} tackles"),
                ("Aerial win %", f"{own[own.event_type == 'aerial'].ok.mean() * 100:.0f}%", f"{(own.event_type == 'aerial').sum()} duels"),
                ("xG conceded", f"{sh_against.xg.sum():.1f}", f"{len(sh_against)} shots · {int(sh_against.is_goal.sum())} goals")])
    st.write("")
    t1, t2, t3, t4, t5 = st.tabs(["🔥 Defensive heat & actions", "🛡️ Where opponents attack us", "⚔️ Duel success map", "⏱️ Line height by period of play", "📋 League comparison"])
    with t1:
        a, b, c = st.columns([1.8, 1.2, 1.2])
        kinds = a.multiselect("Actions", list(KINDS), default=["Tackles", "Interceptions", "Recoveries"], key="da_kinds")
        res = b.radio("Outcome", ["All", "Won", "Lost"], horizontal=True, key="da_res")
        style = c.radio("Style", ["Heat + points", "Heat only", "Points only"], horizontal=True, key="da_style")
        x = d[d.event_type.isin([KINDS[k] for k in kinds])]
        if res == "Won":
            x = x[x.ok]
        elif res == "Lost":
            x = x[~x.ok]
        fig = viz.pitch(height=580, title=f"{team} – {', '.join(kinds).lower() or 'no action'} ({len(x)})")
        if style != "Points only":
            viz.add_heat(fig, x.x, x.y, sigma=1.4, opacity=0.65)
        if style != "Heat only":
            for k, sub in x.groupby("event_type"):
                fig.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{k.title()} ({len(sub)})",
                                         marker=dict(size=7, color=COL[k], symbol=np.where(sub.ok, "circle", "x").tolist(), opacity=0.85, line=dict(color="#0b1220", width=0.5)),
                                         text=[f"{r.player_name} · {int(r.minute)}' · {'won' if r.ok else 'lost'}" for r in sub.itertuples()], hovertemplate="%{text}<extra></extra>"))
        fig.add_vline(x=viz.tx(line), line=dict(color="#fff", dash="dash", width=1.5), annotation_text=f"defensive line {line:.0f}", annotation_font_color="#fff")
        viz.attack_arrow(fig)
        a, b = st.columns([2.4, 1])
        with a:
            ui.plot(fig, key="da_main")
        with b:
            top = x.groupby("player_name").agg(Actions=("ok", "size"), Won=("ok", "sum"), AvgX=("x", "mean")).sort_values("Actions", ascending=False).head(10).round(1).reset_index()
            st.markdown("**Most active defenders**")
            st.dataframe(top.rename(columns={"player_name": "Player", "AvgX": "Avg x"}), hide_index=True, width="stretch", height=420)
    with t2:
        # opponent events flipped into our defending frame (our goal on the left)
        c1, c2 = st.columns(2)
        what = c1.selectbox("Opponent events", ["Pass origins", "Pass destinations", "Shots", "Dribbles"], key="da_what")
        if what == "Pass origins":
            o = opp[opp.event_type == "pass"]; ox, oy = o.x, o.y
        elif what == "Pass destinations":
            o = opp[(opp.event_type == "pass") & opp.ok & opp.end_x.notna()]; ox, oy = o.end_x, o.end_y
        elif what == "Shots":
            o = opp[opp.event_type == "shot"]; ox, oy = o.x, o.y
        else:
            o = opp[opp.event_type == "dribble"]; ox, oy = o.x, o.y
        a, b = st.columns(2)
        with a:
            fig = viz.pitch(height=500, title=f"Opponents' {what.lower()} against {team} (they attack ◀)")
            viz.add_heat(fig, ox, oy, flip=True, sigma=1.4)
            viz.attack_arrow(fig, label="Opponent attacking direction", flip=True)
            ui.plot(fig, key="da_opp_heat")
        with b:
            fig = viz.pitch(height=500, half=False, title=f"Shots conceded ({len(sh_against)}) · xG {sh_against.xg.sum():.1f}")
            viz.add_shot_layer(fig, sh_against, flip=True, lines=True)
            viz.attack_arrow(fig, label="Opponent attacking direction", flip=True)
            ui.plot(fig, key="da_opp_shots")
        op = opp[(opp.event_type == "pass") & opp.ok & opp.end_x.notna()]
        box_in = op[(op.end_x >= 84.3) & op.end_y.between(20.4, 79.6) & ~((op.x >= 84.3) & op.y.between(20.4, 79.6))]
        ui.kpi_row([("Opponent box entries", f"{len(box_in):,}", f"{len(box_in) / max(len(mats) if pick == 'All matches' else 1, 1):.1f} per match", True),
                    ("Entries via wings", f"{(box_in.y.sub(50).abs() > 30).mean() * 100:.0f}%" if len(box_in) else "–", "start outer 20% of width"),
                    ("Shots from inside box", f"{sh_against.zone.isin(['Six-yard box', 'Central box', 'Box – right side', 'Box – left side']).mean() * 100:.0f}%" if len(sh_against) else "–", "of shots conceded")])
    with t3:
        duel = own[own.event_type.isin(["tackle", "aerial"])]
        nx, ny = 8, 5
        ix = np.clip((duel.x / 100 * nx).astype(int), 0, nx - 1); iy = np.clip((duel.y / 100 * ny).astype(int), 0, ny - 1)
        g = duel.assign(ix=ix, iy=iy).groupby(["ix", "iy"]).agg(n=("ok", "size"), win=("ok", "mean")).reset_index()
        fig = viz.pitch(height=560, title=f"{team} – duel win % by zone (tackles + aerials)")
        cw, ch = viz.L / nx, viz.W / ny
        for r in g.itertuples():
            alpha = min(0.8, 0.12 + r.n / g.n.max() * 0.6)
            colr = f"rgba(34,211,166,{alpha:.2f})" if r.win >= 0.5 else f"rgba(248,113,113,{alpha:.2f})"
            fig.add_shape(type="rect", x0=r.ix * cw, x1=(r.ix + 1) * cw, y0=r.iy * ch, y1=(r.iy + 1) * ch, fillcolor=colr, line=dict(color="rgba(255,255,255,0.2)", width=1), layer="above")
            fig.add_annotation(x=(r.ix + 0.5) * cw, y=(r.iy + 0.5) * ch, text=f"<b>{r.win * 100:.0f}%</b><br><span style='font-size:10px'>n={int(r.n)}</span>", showarrow=False, font=dict(size=12, color="#fff"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="da_duel")
        st.caption("Green = duels won more often than not, red = lost; opacity = volume.")
    with t4:
        bands = pd.cut(own.minute, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"])
        dd = own[own.event_type.isin(["tackle", "interception", "clearance"])].assign(band=bands)
        ln = dd.groupby("band", observed=True).x.median()
        wn = wins.assign(band=pd.cut(wins.minute, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"])).groupby("band", observed=True).agg(n=("x", "size"), high=("x", lambda s: (s >= 66.7).mean() * 100))
        a, b = st.columns([1.5, 1])
        with a:
            fig = viz.pitch(height=520, title="Defensive line by period of the match")
            pal = ["#818cf8", "#60a5fa", "#22d3ee", "#34d399", "#facc15", "#f97316", "#f87171"]
            for (bn, xv), col in zip(ln.items(), pal):
                fig.add_shape(type="line", x0=viz.tx(xv), x1=viz.tx(xv), y0=0, y1=viz.W, line=dict(color=col, width=3), layer="above")
                fig.add_annotation(x=viz.tx(xv), y=viz.W + 1.8, text=str(bn), showarrow=False, font=dict(size=10, color=col))
            viz.attack_arrow(fig)
            ui.plot(fig, key="da_line")
        with b:
            fig = go.Figure()
            fig.add_scatter(x=ln.index.astype(str), y=ln.values, mode="lines+markers", name="Line height (x)", line=dict(color=viz.TEAM_A, width=3))
            fig.add_bar(x=wn.index.astype(str), y=wn.high, name="Ball wins in final third %", marker_color=viz.GOLD, opacity=0.5, yaxis="y2")
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="%"))
            ui.plot(viz.style(fig, height=420, title="Line height & high ball wins"), key="da_linechart")
    with t5:
        rows = []
        for t, g in ev.groupby("team"):
            w = g[g.event_type.isin(["tackle", "interception", "recovery"]) & g.ok]
            n = g.match_key.nunique()
            xga = shots[(shots.opponent == t) & ~shots.is_shootout].xg.sum()
            rows.append({"Team": t, "Line (x)": g[g.event_type.isin(["tackle", "interception", "clearance"])].x.median(), "High wins %": (w.x >= 66.7).mean() * 100,
                         "Tackle win %": g[g.event_type == "tackle"].ok.mean() * 100, "Aerial win %": g[g.event_type == "aerial"].ok.mean() * 100,
                         "Interceptions / m": (g.event_type == "interception").sum() / n, "Clearances / m": (g.event_type == "clearance").sum() / n, "xGA / m": xga / n})
        tbl = pd.DataFrame(rows)
        fig = px.scatter(tbl, x="High wins %", y="xGA / m", text="Team", color="Line (x)", color_continuous_scale="Tealgrn", size=[12] * len(tbl))
        fig.update_yaxes(autorange="reversed", title="xG conceded per match (better ↑)")
        fig.update_traces(textposition="top center", textfont_size=9)
        ui.plot(viz.style(fig, height=500, title="Winning it high vs conceding chances", legend=False), key="da_league")
        st.dataframe(tbl.round(1).sort_values("xGA / m"), hide_index=True, width="stretch", height=360)
