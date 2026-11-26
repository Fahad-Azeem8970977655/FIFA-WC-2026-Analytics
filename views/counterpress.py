"""Counter-press: how quickly teams win the ball back after losing it, and where."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import counterpress_table


@st.cache_data(show_spinner="Linking ball losses to regains…")
def _cp(_ev, key="cp"):
    return counterpress_table(_ev)


def render(data):
    cp = _cp(data["ev"])
    st.title("🔄 Counter-Press & Ball Recovery")
    st.caption("A loss = a failed pass, dribble or touch. A regain = the same team's tackle, interception or recovery within the chosen number of seconds. "
               "'Led to shot' = the team shot within 10 seconds of the loss.")
    c1, c2, c3 = st.columns([1.3, 1.4, 1.4])
    teams = ["All teams"] + sorted(cp.team.unique())
    team = c1.selectbox("Team", teams, key="cp_team")
    secs = c2.slider("Regain within (seconds)", 1, 5, 5, key="cp_secs")
    zone = c3.radio("Where the ball was lost", ["Anywhere", "Opponent half (x ≥ 50)", "Final third (x ≥ 66.7)", "Own half (x < 50)"], key="cp_zone")
    d = cp if team == "All teams" else cp[cp.team == team]
    if zone.startswith("Opponent"):
        d = d[d.x >= 50]
    elif zone.startswith("Final"):
        d = d[d.x >= 66.7]
    elif zone.startswith("Own"):
        d = d[d.x < 50]
    d = d.assign(reg=d.regained & (d.gap <= secs))
    ui.kpi_row([("Ball losses", f"{len(d):,}", zone, True), ("Regained", f"{d.reg.mean() * 100:.1f}%", f"within {secs} s · {int(d.reg.sum()):,}"),
                ("Avg time to regain", f"{d[d.reg].gap.mean():.1f} s" if d.reg.any() else "–", ""), ("Losses → shot", f"{d.led_to_shot.mean() * 100:.1f}%", f"xG {d.shot_xg.sum():.1f}"),
                ("Shots after regain", f"{d[d.reg].led_to_shot.mean() * 100:.1f}%" if d.reg.any() else "–", "vs " + f"{d[~d.reg].led_to_shot.mean() * 100:.1f}% when not regained" if (~d.reg).any() else "")])
    st.write("")
    t1, t2, t3 = st.tabs(["🗺️ Maps", "🏆 Team ranking", "👤 Who wins it back"])
    with t1:
        a, b = st.columns(2)
        with a:
            fig = viz.pitch(height=470, title="Where the ball is lost")
            viz.add_heat(fig, d.x, d.y, sigma=1.4)
            viz.attack_arrow(fig)
            ui.plot(fig, key="cp_loss")
        with b:
            r = d[d.reg]
            fig = viz.pitch(height=470, title=f"Regains within {secs} s: loss → recovery ({len(r)})")
            rr = r if len(r) <= 500 else r.sample(500, random_state=1)
            for k, col in (("tackle", viz.TEAM_B), ("interception", viz.TEAM_A), ("recovery", viz.GREEN)):
                s = rr[rr.win_type == k]
                if len(s):
                    viz._arrow_group(fig, viz.tx(s.x), viz.ty(s.y), viz.tx(s.win_x), viz.ty(s.win_y), col, f"{k.title()} ({len(s)})",
                                     [f"{p} · {g:.1f}s after loss" for p, g in zip(s.win_player, s.gap)], width=1.4, opacity=0.65)
            viz.attack_arrow(fig)
            ui.plot(fig, key="cp_arrows")
        nx, ny = 8, 5
        ix = np.clip((d.x / 100 * nx).astype(int), 0, nx - 1); iy = np.clip((d.y / 100 * ny).astype(int), 0, ny - 1)
        g = d.assign(ix=ix, iy=iy).groupby(["ix", "iy"]).agg(n=("reg", "size"), p=("reg", "mean")).reset_index()
        fig = viz.pitch(height=520, title="Counter-press success by zone where the ball was lost")
        cw, ch = viz.L / nx, viz.W / ny
        pm = max(g.p.max(), 0.01)
        for r in g.itertuples():
            if r.n < 5:
                continue
            fig.add_shape(type="rect", x0=r.ix * cw, x1=(r.ix + 1) * cw, y0=r.iy * ch, y1=(r.iy + 1) * ch, fillcolor=viz.rgba(viz.GREEN, 0.15 + 0.65 * r.p / pm), line=dict(color="rgba(255,255,255,0.2)", width=1), layer="above")
            fig.add_annotation(x=(r.ix + 0.5) * cw, y=(r.iy + 0.5) * ch, text=f"<b>{r.p * 100:.0f}%</b><br><span style='font-size:9px'>n={int(r.n)}</span>", showarrow=False, font=dict(size=11, color="#fff"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="cp_zone_fig")
    with t2:
        base = cp.assign(reg=cp.regained & (cp.gap <= secs))
        hi = base[base.x >= 50]
        t = base.groupby("team").agg(Losses=("reg", "size"), Regain=("reg", "mean"), ShotAfterLoss=("led_to_shot", "mean")).join(hi.groupby("team").agg(HighLosses=("reg", "size"), HighRegain=("reg", "mean"))).reset_index()
        t["Regain"] *= 100; t["HighRegain"] *= 100; t["ShotAfterLoss"] *= 100
        fig = px.scatter(t, x="HighLosses", y="HighRegain", text="team", size="Losses", color="Regain", color_continuous_scale="Tealgrn")
        fig.update_traces(textposition="top center", textfont_size=9)
        fig.update_xaxes(title="Ball losses in the opponent half"); fig.update_yaxes(title=f"Regained within {secs}s (%)")
        ui.plot(viz.style(fig, height=520, title="Counter-pressing in the opponent half: volume vs success", legend=False), key="cp_rank")
        st.dataframe(t.round(1).sort_values("HighRegain", ascending=False).rename(columns={"team": "Team", "Regain": "Regain %", "ShotAfterLoss": "Shot after loss %", "HighRegain": "High regain %", "HighLosses": "Losses opp. half"}), hide_index=True, width="stretch", height=340)
    with t3:
        a, b = st.columns(2)
        r = d[d.reg]
        with a:
            w = r.groupby(["win_player", "team"]).size().reset_index(name="Regains").sort_values("Regains", ascending=False).head(15)
            fig = go.Figure(go.Bar(y=(w.win_player + " (" + w.team + ")")[::-1], x=w.Regains[::-1], orientation="h", marker_color=viz.GREEN))
            ui.plot(viz.style(fig, height=470, title="Players who most often win it straight back", legend=False), key="cp_pw")
        with b:
            l = d.groupby(["player_name", "team"]).agg(Losses=("reg", "size"), Led_to_shot=("led_to_shot", "sum"), xG_conceded_proxy=("shot_xg", "sum")).reset_index().sort_values("Losses", ascending=False).head(15)
            st.markdown("**Most ball losses (and what followed)**")
            st.dataframe(l.round(2).rename(columns={"player_name": "Player", "team": "Team", "Led_to_shot": "Led to own shot", "xG_conceded_proxy": "Own xG after"}), hide_index=True, width="stretch", height=470)
