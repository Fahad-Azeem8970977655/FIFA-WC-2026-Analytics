"""Match Story: win-probability graph, animated replay and downloadable match report."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import win_probability


def _pick(data):
    m = data["matches"].sort_values("kickoff_utc")
    labels = m.label.tolist()
    st.session_state.setdefault("ms_match", m[m.stage.astype(str) == "Final"].label.iloc[0])
    lab = st.selectbox("Match", labels, key="ms_match")
    return m[m.label == lab].iloc[0]


def wp_figure(wp: pd.DataFrame, home: str, away: str, shots: pd.DataFrame, height: int = 420) -> go.Figure:
    fig = go.Figure()
    for col, name, color in (("home", f"{home} win", viz.TEAM_A), ("draw", "Draw", "#64748b"), ("away", f"{away} win", viz.TEAM_B)):
        fig.add_trace(go.Scatter(x=wp.minute, y=wp[col] * 100, mode="lines", stackgroup="one", name=name, line=dict(width=0.5, color=color), fillcolor=viz.rgba(color, "aa"),
                                 hovertemplate=name + " %{y:.0f}%<extra></extra>"))
    s = shots[(~shots.is_shootout)]
    for r in s[s.is_goal].itertuples():
        fig.add_vline(x=r.minute_total, line=dict(color=viz.GOLD, width=2, dash="dot"))
        fig.add_annotation(x=r.minute_total, y=102, text=f"⚽ {viz.short_name(r.player_name)} {int(r.minute)}'", showarrow=False, font=dict(size=11, color=viz.gold_text()), yanchor="bottom")
    big = s[(s.xg >= 0.3) & ~s.is_goal]
    fig.add_trace(go.Scatter(x=big.minute_total, y=[3] * len(big), mode="markers", name="Big chance missed", marker=dict(symbol="triangle-up", size=11, color="#fff", opacity=0.8),
                             text=[f"{r.player_name} ({r.team}) xG {r.xg:.2f} · {r.result}" for r in big.itertuples()], hovertemplate="%{text}<extra></extra>"))
    fig.update_yaxes(range=[0, 112], title="Probability %")
    fig.update_xaxes(title="Minute")
    return viz.style(fig, height=height, title="Win probability")


def replay_figure(ev: pd.DataFrame, shots: pd.DataFrame, home: str, away: str, window: int = 3, step: int = 1) -> go.Figure:
    e = ev[(ev.period_ord < 5) & (ev.event_type == "pass") & ev.end_x.notna()]
    end = int(max(90, e.minute.max()))
    s = shots[~shots.is_shootout]
    fig = viz.pitch(height=620)
    viz.label_teams(fig, home, away)
    viz.attack_arrow(fig)

    def frame_traces(m):
        out = []
        for team, flip, color in ((home, False, viz.TEAM_A), (away, True, viz.TEAM_B)):
            p = e[(e.team == team) & (e.minute > m - window) & (e.minute <= m)]
            xs, ys = [], []
            for r in p.itertuples():
                xs += [viz.tx(r.x, flip), viz.tx(r.end_x, flip), None]
                ys += [viz.ty(r.y, flip), viz.ty(r.end_y, flip), None]
            out.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2), opacity=0.7, hoverinfo="skip", showlegend=False))
            out.append(go.Scatter(x=viz.tx(p.end_x, flip), y=viz.ty(p.end_y, flip), mode="markers", marker=dict(size=6, color=color), hoverinfo="skip", showlegend=False))
        sh = s[(s.minute_total > m - window) & (s.minute_total <= m)]
        for team, flip, color in ((home, False, viz.TEAM_A), (away, True, viz.TEAM_B)):
            t = sh[sh.team == team]
            out.append(go.Scatter(x=viz.tx(t.x_opta, flip), y=viz.ty(t.y_opta, flip), mode="markers", showlegend=False,
                                  marker=dict(size=10 + t.xg.fillna(0.05) * 40, color=["#fbbf24" if g else "#fff" for g in t.is_goal], symbol=["star" if g else "circle" for g in t.is_goal], line=dict(color=color, width=2)),
                                  text=[f"{r.player_name} {r.xg:.2f} xG · {r.result}" for r in t.itertuples()], hovertemplate="%{text}<extra></extra>"))
        return out

    minutes = list(range(step, end + 1, step))
    fig.add_traces(frame_traces(minutes[0]))
    frames = []
    for m in minutes:
        sm = s[(s.minute_total <= m) & s.is_goal]
        sh_, sa_ = int((sm.scorer_team == home).sum()), int((sm.scorer_team == away).sum())
        frames.append(go.Frame(data=frame_traces(m), name=str(m),
                               layout=dict(title=dict(text=f"<b>{home} {sh_} – {sa_} {away}</b>  ·  {m}'", x=0.5, font=dict(size=18)))))
    # frames must target the traces we added (they are the last 6)
    base = len(fig.data) - 6
    for f in frames:
        f.traces = list(range(base, base + 6))
    fig.frames = frames
    fig.update_layout(
        title=dict(text=f"<b>{home} 0 – 0 {away}</b>  ·  {minutes[0]}'", x=0.5, font=dict(size=18)),
        updatemenus=[dict(type="buttons", direction="left", x=0.02, y=-0.02, xanchor="left", yanchor="top", pad=dict(t=0, r=10), bgcolor=viz.THEME["panel2"], font=dict(color=viz.THEME["text"]),
                          buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.18, len=0.8, y=-0.02, yanchor="top", currentvalue=dict(prefix="Minute ", font=dict(color=viz.THEME["text"])), pad=dict(t=0),
                      steps=[dict(method="animate", label=str(m), args=[[str(m)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for m in minutes])],
        margin=dict(l=6, r=6, t=50, b=60))
    return fig


def report_html(data, mr: pd.Series) -> str:
    mk, home, away = mr.match_key, mr.home_team, mr.away_team
    shots = data["shots"][data["shots"].match_key == mk]
    ev = data["ev"][data["ev"].match_key == mk]
    tm = data["tm"][data["tm"].match_key == mk].set_index("team")
    pm = data["pm"][data["pm"].match_key == mk]
    goals = data["goals"][data["goals"].match_key == mk].sort_values("minute_total")
    has_et = bool((ev.period_ord >= 3).any())
    wp = win_probability(mk, home, away, data["shots"], data["tm"], has_et)
    sh = shots[~shots.is_shootout]

    figs = []
    figs.append(("Win probability", wp_figure(wp, home, away, shots, 380)))
    figs.append(("xG race", viz.xg_race(sh, home, away, height=340)))
    f = viz.pitch(height=520)
    viz.label_teams(f, home, away)
    for t, flip in ((home, False), (away, True)):
        viz.add_shot_layer(f, sh[sh.team == t], flip=flip, lines=True, name_prefix=f"{t[:3].upper()} · ")
    viz.attack_arrow(f)
    figs.append(("Shot map", f))
    for t, color in ((home, viz.TEAM_A), (away, viz.TEAM_B)):
        figs.append((f"{t} – pass network", viz.pass_network(ev[(ev.team == t) & (ev.period_ord < 5)], min_passes=4, color=color, height=430)))

    rows = [("Possession %", "possession_pct"), ("xG", "xg"), ("Shots", "total_shots"), ("On target", "shots_on_target"), ("Big chances", "big_chances"), ("Corners", "corners"),
            ("Passes", "fm_passes"), ("Accurate passes", "fm_accurate_passes"), ("Tackles", "fm_tackles"), ("Interceptions", "fm_interceptions"), ("Fouls", "fouls")]
    stat = "".join(f"<tr><td class='n'>{tm.loc[home, c]:.4g}</td><td>{lbl}</td><td class='n'>{tm.loc[away, c]:.4g}</td></tr>" for lbl, c in rows if c in tm.columns and home in tm.index and away in tm.index)
    gl = "".join(f"<li><b>{int(r.minute)}'</b> {html.escape(r.player_name)} ({html.escape(r.scorer_team)}) – {r.pattern}"
                 f"{' · assist ' + html.escape(r.assist_player) if isinstance(r.assist_player, str) else ''} · xG {r.xg:.2f}</li>" for r in goals.itertuples()) or "<li>No in-play goals</li>"
    top = pm.sort_values("rating_avg", ascending=False).head(6)
    tp = "".join(f"<tr><td>{html.escape(r.player_name)}</td><td>{html.escape(r.team)}</td><td class='n'>{r.rating_avg:.1f}</td><td class='n'>{int(r.goals)}</td><td class='n'>{int(r.assists)}</td></tr>" for r in top.itertuples())
    sq = data["seqs"][data["seqs"].match_key == mk].sort_values(["shot_goal", "ends_in_shot", "n_passes"], ascending=False).head(5)
    sqh = "".join(f"<tr><td>{html.escape(r.team)}</td><td class='n'>{int(r.minute)}'</td><td class='n'>{int(r.n_passes)}</td><td>{r.end_reason}</td></tr>" for r in sq.itertuples())
    blocks, first = [], True
    for title, fg in figs:
        fg.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220")
        blocks.append(f"<div class='card'><h3>{html.escape(title)}</h3>" + fg.to_html(full_html=False, include_plotlyjs="cdn" if first else False, config={"displayModeBar": False}) + "</div>")
        first = False
    pens = f"<div class='sub'>Penalties {int(mr.home_pens)}–{int(mr.away_pens)} · Winner {html.escape(str(mr.winner))}</div>" if mr.went_to_penalties else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(home)} v {html.escape(away)} – Match report</title><style>
body{{background:#0b1220;color:#e6edf7;font-family:Inter,Segoe UI,Arial,sans-serif;margin:0;padding:24px;max-width:1100px;margin:auto}}
h1{{margin:0}} .sub{{color:#8fa3bf}} .hero{{background:linear-gradient(145deg,#111a2e,#0e1730);border:1px solid #223;border-radius:16px;padding:22px;text-align:center;margin-bottom:16px}}
.score{{font-size:46px;font-weight:900}} .card{{background:#111a2e;border:1px solid #1e2b45;border-radius:14px;padding:14px;margin-bottom:14px}}
table{{width:100%;border-collapse:collapse}} td,th{{padding:6px 8px;border-bottom:1px solid #1e2b45;text-align:left}} td.n{{text-align:center;font-weight:700}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} h3{{margin:0 0 8px 0;color:#22d3ee}} li{{margin:6px 0}}
</style></head><body><div class='hero'><div class='sub'>{mr.stage} · {mr.date} · {mk}</div>
<div class='score'>{html.escape(home)} {int(mr.home_goals)} – {int(mr.away_goals)} {html.escape(away)}</div>{pens}</div>
<div class='grid'><div class='card'><h3>Goals</h3><ul>{gl}</ul></div><div class='card'><h3>Key stats</h3><table>{stat}</table></div></div>
{''.join(blocks)}
<div class='grid'><div class='card'><h3>Top-rated players</h3><table><tr><th>Player</th><th>Team</th><th>Rating</th><th>G</th><th>A</th></tr>{tp}</table></div>
<div class='card'><h3>Best passing sequences</h3><table><tr><th>Team</th><th>Min</th><th>Passes</th><th>Ended</th></tr>{sqh}</table></div></div>
<div class='sub'>Generated by WC 2026 Analytics dashboard · xG: FotMob · events: WhoScored-style feed.</div></body></html>"""


def render(data):
    st.title("🎬 Match Story")
    mr = _pick(data)
    mk, home, away = mr.match_key, mr.home_team, mr.away_team
    ui.scoreboard(mr)
    shots = data["shots"][data["shots"].match_key == mk]
    ev = data["ev"][data["ev"].match_key == mk]
    has_et = bool((ev.period_ord >= 3).any())
    t1, t2, t3 = st.tabs(["📉 Win probability", "▶️ Replay", "📄 Match report"])
    with t1:
        adj = st.checkbox("Update scoring rates with the xG created so far", True, key="ms_adj")
        wp = win_probability(mk, home, away, data["shots"], data["tm"], has_et, adjust=adj)
        ui.plot(wp_figure(wp, home, away, shots), key="ms_wp")
        d = wp.assign(swing=wp.home.diff().fillna(0))
        top = d.reindex(d.swing.abs().sort_values(ascending=False).index).head(6)
        sh = shots[~shots.is_shootout]
        rows = []
        for r in top.itertuples():
            ev_ = sh[(sh.minute_total == r.minute) & sh.is_goal]
            what = ", ".join(f"{x.player_name} ({x.scorer_team})" for x in ev_.itertuples()) or "xG-driven shift"
            rows.append({"Minute": int(r.minute), f"{home} win % change": round(r.swing * 100, 1), "Moment": what, "Score after": f"{int(r.gh)}–{int(r.ga)}"})
        st.markdown("**Biggest swings**")
        st.dataframe(pd.DataFrame(rows).sort_values("Minute"), hide_index=True, width="stretch")
        st.caption("Model: independent Poisson goal rates from each side's tournament xG for/against (geometric blend), updated with in-match xG; remaining-goal difference is Skellam distributed.")
    with t2:
        c1, c2 = st.columns(2)
        window = c1.slider("Trail length (minutes of passes shown)", 1, 8, 3, key="ms_window")
        step = c2.slider("Minutes per frame", 1, 5, 2, key="ms_step")
        ui.plot(replay_figure(ev, shots, home, away, window=window, step=step), key="ms_replay")
        st.caption("Press ▶ Play or drag the slider. Lines = passes in the last few minutes (home ▶ cyan, away ◀ orange, mirrored); circles = shots (size = xG); stars = goals.")
    with t3:
        st.markdown("One-click, shareable HTML report: scoreline, goals, key stats, win probability, xG race, shot map, pass networks, top players and best sequences.")
        if st.button("📄 Build report", key="ms_build"):
            with st.spinner("Building report…"):
                st.session_state["ms_report"] = (mk, report_html(data, mr))
        rep = st.session_state.get("ms_report")
        if rep and rep[0] == mk:
            st.download_button("⬇️ Download match report (HTML)", rep[1].encode("utf-8"), f"{mk}_{home}_v_{away}_report.html".replace(" ", "_"), "text/html", key="ms_dl")
            st.success(f"Report ready ({len(rep[1]) / 1e6:.1f} MB). Open the downloaded file in any browser.")
