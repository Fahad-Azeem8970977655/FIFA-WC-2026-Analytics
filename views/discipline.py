"""Discipline & duels: fouls, cards, aerial duels, tackles, offsides."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


def render(data):
    ev, tm = data["ev"], data["tm"]
    ev = ev[ev.period_ord < 5]
    st.title("🟨 Discipline & Duels")
    teams = ["All teams"] + sorted(ev.team.unique())
    team = st.selectbox("Team", teams, key="di_team")
    e = ev if team == "All teams" else ev[ev.team == team]
    tmf = tm if team == "All teams" else tm[tm.team == team]
    ui.kpi_row([
        ("Fouls committed", int((e[e.event_type == "foul"].outcome == "Unsuccessful").sum()), f"{tmf.fouls.sum() / max(len(tmf), 1):.1f} per team-match", True),
        ("Yellow cards", int(tmf.yellow_cards.sum()), ""),
        ("Red cards", int(tmf.red_cards.sum()), ""),
        ("Aerial duels won", f"{e[e.event_type == 'aerial'].ok.mean() * 100:.0f}%", f"{(e.event_type == 'aerial').sum():,} contests"),
        ("Tackles won", f"{e[e.event_type == 'tackle'].ok.mean() * 100:.0f}%", f"{(e.event_type == 'tackle').sum():,} tackles"),
    ])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["🟨 Fouls & cards", "🤼 Duels", "🚩 Offsides", "📋 Tables"])
    with t1:
        f = e[(e.event_type == "foul") & (e.outcome == "Unsuccessful")]
        c = e[e.event_type == "card"]
        a, b = st.columns([2.2, 1.2])
        with a:
            fig = viz.pitch(height=540, title="Where fouls are committed (own attacking frame ▶)")
            viz.add_heat(fig, f.x, f.y, sigma=1.3, opacity=0.7)
            fig.add_trace(go.Scatter(x=viz.tx(c.x), y=viz.ty(c.y), mode="markers", name=f"Cards ({len(c)})", marker=dict(symbol="square", size=11, color=viz.GOLD, line=dict(color="#0b1220", width=1)),
                                     text=[f"{r.player_name} ({r.team}) · {int(r.minute)}'" for r in c.itertuples()], hovertemplate="%{text}<extra></extra>"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="di_fouls")
        with b:
            bands = pd.cut(f.minute, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"]).value_counts().sort_index()
            fig = go.Figure(go.Bar(x=bands.index.astype(str), y=bands.values, marker_color=viz.TEAM_B))
            ui.plot(viz.style(fig, height=250, title="Fouls by minute band", legend=False), key="di_fb")
            cb = pd.cut(c.minute, [-1, 15, 30, 45, 60, 75, 90, 150], labels=["0–15", "16–30", "31–45", "46–60", "61–75", "76–90", "90+"]).value_counts().sort_index()
            fig = go.Figure(go.Bar(x=cb.index.astype(str), y=cb.values, marker_color=viz.GOLD))
            ui.plot(viz.style(fig, height=250, title="Cards by minute band", legend=False), key="di_cb")
        st.caption("A foul is attributed to the side flagged 'Unsuccessful' in the event feed (committed). Card colour is not distinguished in the event feed; team-level yellow/red counts come from match statistics.")
    with t2:
        a, b = st.columns(2)
        for col, kind, nm in ((a, "aerial", "Aerial duels"), (b, "tackle", "Tackles")):
            with col:
                d = e[e.event_type == kind]
                fig = viz.pitch(height=430, title=f"{nm} (won ● / lost ✕)")
                for ok, colr, sym in ((True, viz.GREEN, "circle"), (False, viz.RED, "x")):
                    s = d[d.ok == ok]
                    fig.add_trace(go.Scatter(x=viz.tx(s.x), y=viz.ty(s.y), mode="markers", name=f"{'Won' if ok else 'Lost'} ({len(s)})", marker=dict(size=6, color=colr, symbol=sym, opacity=0.6),
                                             text=[f"{r.player_name} · {int(r.minute)}'" for r in s.itertuples()], hovertemplate="%{text}<extra></extra>"))
                viz.attack_arrow(fig)
                ui.plot(fig, key=f"di_{kind}")
        d = e[e.event_type == "aerial"].groupby("player_name").agg(Duels=("ok", "size"), Won=("ok", "sum")).query("Duels >= 12")
        d["Win %"] = (d.Won / d.Duels * 100).round(0)
        top = d.sort_values("Win %", ascending=False).head(12).reset_index().rename(columns={"player_name": "Player"})
        st.markdown("**Best aerial duellists (≥ 12 duels)**")
        st.dataframe(top, hide_index=True, width="stretch")
    with t3:
        og, op = e[e.event_type == "offsidegiven"], e[e.event_type == "offsideprovoked"]
        a, b = st.columns(2)
        with a:
            fig = viz.pitch(height=430, title=f"Caught offside ({len(og)})")
            viz.add_heat(fig, og.x, og.y, sigma=1.2, opacity=0.6)
            fig.add_trace(go.Scatter(x=viz.tx(og.x), y=viz.ty(og.y), mode="markers", marker=dict(size=6, color=viz.TEAM_B), showlegend=False,
                                     text=[f"{r.player_name} · {int(r.minute)}'" for r in og.itertuples()], hovertemplate="%{text}<extra></extra>"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="di_off1")
        with b:
            fig = viz.pitch(height=430, title=f"Offside traps sprung ({len(op)})")
            viz.add_heat(fig, op.x, op.y, sigma=1.2, opacity=0.6)
            fig.add_trace(go.Scatter(x=viz.tx(op.x), y=viz.ty(op.y), mode="markers", marker=dict(size=6, color=viz.TEAM_A), showlegend=False,
                                     text=[f"{r.player_name} · {int(r.minute)}'" for r in op.itertuples()], hovertemplate="%{text}<extra></extra>"))
            viz.attack_arrow(fig)
            ui.plot(fig, key="di_off2")
    with t4:
        g = ev.groupby("team").agg(Fouls=("event_type", lambda s: 0)).reset_index()
        fouls = ev[(ev.event_type == "foul") & (ev.outcome == "Unsuccessful")].groupby("team").size()
        aer = ev[ev.event_type == "aerial"].groupby("team").ok.mean() * 100
        tak = ev[ev.event_type == "tackle"].groupby("team").ok.mean() * 100
        off = ev[ev.event_type == "offsidegiven"].groupby("team").size()
        trap = ev[ev.event_type == "offsideprovoked"].groupby("team").size()
        cards = tm.groupby("team").agg(Yellow=("yellow_cards", "sum"), Red=("red_cards", "sum"), M=("match_key", "nunique"))
        tbl = cards.join(pd.DataFrame({"Fouls": fouls, "Aerial win %": aer, "Tackle win %": tak, "Offsides": off, "Traps sprung": trap})).reset_index()
        tbl["Fouls / match"] = (tbl.Fouls / tbl.M).round(1)
        st.dataframe(tbl.round(1).sort_values("Fouls", ascending=False), hide_index=True, width="stretch", height=480)
        pl = ev[(ev.event_type == "foul") & (ev.outcome == "Unsuccessful")].groupby(["player_name", "team"]).size().reset_index(name="Fouls").sort_values("Fouls", ascending=False).head(15)
        cp = ev[ev.event_type == "card"].groupby(["player_name", "team"]).size().reset_index(name="Cards").sort_values("Cards", ascending=False).head(15)
        c1, c2 = st.columns(2)
        c1.markdown("**Most fouls committed**"); c1.dataframe(pl, hide_index=True, width="stretch")
        c2.markdown("**Most cards**"); c2.dataframe(cp, hide_index=True, width="stretch")
