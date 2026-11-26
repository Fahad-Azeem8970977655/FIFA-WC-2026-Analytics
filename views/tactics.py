"""Tactics Lab: xT, momentum, field tilt, pressing (PPDA), defensive line, high turnovers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

TACT_LABELS = {
    "field_tilt": "Field tilt %", "ppda": "PPDA", "def_line": "Defensive line (x)", "high_turnovers": "High turnovers",
    "xt": "xT created", "fwd_share": "Forward pass %", "avg_pass_len": "Avg pass length (m)", "long_ball_share": "Long balls %",
    "prog_passes": "Progressive passes", "box_entries": "Passes into box", "seq_passes": "Passes / sequence",
}


def render(data):
    m, ev, tact, shots, goals = data["matches"], data["ev"], data["tact"], data["shots"], data["goals"]
    st.title("🧪 Tactics Lab")
    st.caption("Expected Threat (xT) values every completed pass by how much it raises the chance of scoring. "
               "PPDA = opponent passes in their own 60% per defensive action (lower = more intense press). Field tilt = share of final-third passes.")
    t1, t2, t3 = st.tabs(["🎛️ Match tactics", "🔥 xT model & leaders", "🌍 Tournament tactical profiles"])

    with t1:
        final = m[m.stage.astype(str) == "Final"].label.iloc[0]
        st.session_state.setdefault("tx_match", final)
        label = st.selectbox("Match", m.sort_values("kickoff_utc").label.tolist(), key="tx_match")
        mr = m[m.label == label].iloc[0]
        mk, home, away = mr.match_key, mr.home_team, mr.away_team
        ui.scoreboard(mr)
        e = ev[(ev.match_key == mk) & (ev.period_ord < 5)]
        tr = tact[tact.match_key == mk].set_index("team")

        # KPI cards
        cols = st.columns(2)
        for col, t, color in ((cols[0], home, "cyan"), (cols[1], away, "org")):
            with col:
                r = tr.loc[t]
                st.markdown(f"<span class='pill {color}'>{t}</span>", unsafe_allow_html=True)
                ui.kpi_row([("Field tilt", f"{r.field_tilt:.0f}%", "final-third pass share"), ("PPDA", f"{r.ppda:.1f}", "lower = harder press"),
                            ("Def. line", f"{r.def_line:.0f}", "median x of defensive actions"),
                            ("Turnovers won", int(r.high_turnovers), "won in final third"), ("xT", f"{r.xt:.2f}", f"{int(r.prog_passes)} prog. passes")])

        # momentum
        sh = shots[(shots.match_key == mk) & ~shots.is_shootout]
        thr = e[(e.event_type == "pass") & e.ok][["team", "minute", "xt"]].assign(threat=lambda d: d.xt.clip(lower=0))
        thr = pd.concat([thr[["team", "minute", "threat"]], sh.assign(threat=sh.xg.fillna(0) * 1.5)[["team", "minute", "threat"]]])
        win = st.slider("Momentum smoothing (minutes)", 3, 15, 7, key="tx_win")
        ui.plot(viz.momentum(thr, home, away, goals[goals.match_key == mk], window=win), key="tx_mom")

        # field tilt timeline
        p = e[(e.event_type == "pass") & (e.x >= 66.7)]
        mins = np.arange(0, int(e.minute.max()) + 1)
        ct = {t: p[p.team == t].groupby("minute").size().reindex(mins, fill_value=0).rolling(win * 2, min_periods=1).sum() for t in (home, away)}
        tilt = ct[home] / (ct[home] + ct[away]).replace(0, np.nan) * 100
        fig = go.Figure(go.Scatter(x=mins, y=tilt, mode="lines", line=dict(color=viz.TEAM_A, width=3), fill="tozeroy", fillcolor="rgba(34,211,238,0.18)", name=home))
        fig.add_hline(y=50, line=dict(color=viz.ref(), dash="dash"))
        fig.update_yaxes(range=[0, 100], title=f"{home} share of final-third passes %")
        fig.update_xaxes(title="Minute")
        ui.plot(viz.style(fig, height=250, title="Territorial dominance (rolling field tilt)", legend=False), key="tx_tilt")

        # pressing maps + xT passes
        a, b = st.columns(2)
        for col, t, color in ((a, home, viz.TEAM_A), (b, away, viz.TEAM_B)):
            with col:
                fig = viz.pitch(height=430, title=f"{t} – defensive actions")
                d = e[(e.team == t) & e.event_type.isin(["tackle", "interception", "recovery", "clearance"]) & e.ok]
                cmap = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN, "clearance": viz.GOLD}
                viz.add_heat(fig, d.x, d.y, sigma=1.5, opacity=0.5)
                for k, sub in d.groupby("event_type"):
                    fig.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{k.title()} ({len(sub)})",
                                             marker=dict(size=8, color=cmap[k], line=dict(color="#0b1220", width=0.5)),
                                             text=[f"{r.player_name} · {int(r.minute)}'" for r in sub.itertuples()], hovertemplate="%{text}<extra></extra>"))
                line = tr.loc[t].def_line
                fig.add_vline(x=viz.tx(line), line=dict(color="#fff", dash="dash", width=1.5), annotation_text=f"line {line:.0f}", annotation_font_color="#fff")
                viz.attack_arrow(fig)
                ui.plot(fig, key=f"tx_press_{t}")
        ui.section("Most threatening passes (xT)")
        c1, c2 = st.columns([1, 3])
        tsel = c1.selectbox("Team", [home, away], key="tx_team")
        topn = c1.slider("Passes shown", 10, 60, 25, key="tx_topn")
        c1.caption("Colour = xT added. Hover for passer, receiver and value.")
        pp = e[(e.team == tsel) & (e.event_type == "pass") & e.ok].nlargest(topn, "xt")
        fig = viz.pitch(height=500)
        viz.add_pass_layer(fig, pp, mode="By xT added", width=2.6, opacity=0.9)
        viz.attack_arrow(fig)
        with c2:
            ui.plot(fig, key="tx_xtpass")

    with t2:
        grid = data["xt_grid"]
        a, b = st.columns([1.6, 1])
        with a:
            ui.plot(viz.xt_surface(grid), key="tx_surface")
        with b:
            st.markdown("**How it works.** The pitch is split into a 16 × 12 grid. For every cell the model combines the probability of shooting there, "
                        "the expected goal value of those shots, and where completed passes move the ball next; this is solved iteratively "
                        "(Singh, 2018) using this tournament's own passes and shots. A pass is worth *xT(end) − xT(start)*.")
            ui.insight("Threat is concentrated in the central zone right in front of goal; passes into that area are worth the most.")
            tot = data["totals"]
            top = tot[tot.minutes >= 270].sort_values("xt_per90", ascending=False).head(12)[["player_name", "national_team", "position_group", "minutes", "xt", "xt_per90"]]
            top.columns = ["Player", "Team", "Pos", "Min", "xT", "xT /90"]
            st.markdown("**Top xT creators per 90 (≥ 270 min)**")
            st.dataframe(top.round(2), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            fig = viz.pitch(height=430, title="Where passes add threat (end zone of valuable passes)")
            vp = ev[(ev.event_type == "pass") & ev.ok & (ev.xt > 0.02)]
            viz.add_heat(fig, vp.end_x, vp.end_y, sigma=1.3)
            viz.attack_arrow(fig)
            ui.plot(fig, key="tx_valuable")
        with c2:
            ta = ev.groupby("team").xt.sum().sort_values(ascending=False).head(15)
            fig = px.bar(x=ta.values[::-1], y=ta.index[::-1], orientation="h", color_discrete_sequence=[viz.GOLD])
            fig.update_layout(xaxis_title="Total xT created", yaxis_title=None)
            ui.plot(viz.style(fig, height=430, title="Teams by total xT", legend=False), key="tx_teamxt")

    with t3:
        agg = tact.groupby("team")[list(TACT_LABELS)].mean().reset_index()
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(agg, x="ppda", y="field_tilt", text="team", color="xt", color_continuous_scale="Tealgrn", size="high_turnovers")
            fig.update_xaxes(title="PPDA (← more intense press)", autorange="reversed")
            fig.update_yaxes(title="Field tilt %")
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Press intensity vs territorial control", legend=False), key="tx_s1")
        with c2:
            fig = px.scatter(agg, x="def_line", y="fwd_share", text="team", color="long_ball_share", color_continuous_scale="Sunset", size="prog_passes")
            fig.update_xaxes(title="Defensive line height (higher = more aggressive)")
            fig.update_yaxes(title="Forward pass share %")
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=520, title="Line height vs directness (colour = long balls %)", legend=False), key="tx_s2")
        out = agg.rename(columns=TACT_LABELS).round(2).sort_values("xT created", ascending=False)
        st.dataframe(out, hide_index=True, width="stretch", height=420)
        st.download_button("⬇️ Download tactical profiles (CSV)", out.to_csv(index=False).encode(), "wc2026_team_tactics.csv", "text/csv")
