"""Home page: hero banner, KPI cards (template style), highlights and quick-launch buttons."""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

NAV: dict = {}  # filled by app.py: {section: {page title: module}}
ASSETS = Path(__file__).resolve().parent.parent / "assets"

_CSS = """
<style>
.hero { display:flex; align-items:center; gap:28px; background:linear-gradient(120deg,#02070d 0%%,#06131f 55%%,#0b2a3a 100%%); border-radius:22px; padding:22px 30px 22px 28px;
        border:1px solid rgba(255,255,255,.08); margin-bottom:18px; overflow:hidden; }
.hero .tro { height:270px; width:auto; flex:0 0 auto; mix-blend-mode:lighten; }
.hero .mid { flex:1 1 auto; min-width:0; color:#fff; }
.hero .eyebrow { color:#22d3a6; font-weight:700; letter-spacing:.16em; font-size:.78rem; text-transform:uppercase; }
.hero h1 { color:#fff; font-size:2.4rem; line-height:1.08; margin:6px 0 10px 0; padding:0; font-weight:900; }
.hero h1 span { color:#fbbf24; }
.hero p { color:#cbd5e1; font-size:.98rem; max-width:560px; margin:0 0 12px 0; }
.hero .chips span { display:inline-block; margin:0 6px 6px 0; padding:3px 11px; border-radius:999px; font-size:.74rem; font-weight:700;
                    background:rgba(255,255,255,.08); color:#e2e8f0; border:1px solid rgba(255,255,255,.14); }
.hero .cover { height:260px; border-radius:12px; flex:0 0 auto; box-shadow:0 10px 30px rgba(0,0,0,.5); }
@media (max-width: 1100px) { .hero .cover { display:none; } }
@media (max-width: 800px) { .hero .tro { height:170px; } .hero h1 { font-size:1.7rem; } }
.hk { position:relative; background:linear-gradient(145deg,var(--card),var(--card2)); border:1px solid var(--line); border-left:6px solid var(--green);
      border-radius:18px; padding:16px 18px 14px 18px; min-height:138px; box-shadow:var(--shadow); height:100%%; }
.hk .l { color:var(--muted); font-size:.86rem; font-weight:600; display:flex; align-items:center; gap:6px; line-height:1.2; }
.hk .ic { font-size:1.05rem; }
.hk .q { margin-left:auto; width:17px; height:17px; border-radius:50%%; border:1.5px solid var(--muted); color:var(--muted); font-size:.68rem; font-weight:800;
         display:inline-flex; align-items:center; justify-content:center; cursor:help; flex:0 0 auto; }
.hk .v { color:var(--text); font-size:1.85rem; font-weight:800; line-height:1.15; margin-top:8px; overflow-wrap:anywhere; }
.hk .s { color:var(--muted); font-size:.76rem; margin-top:3px; }
.hk.tall { min-height:150px; }
.hk.gold { border-left-color:var(--gold); } .hk.cyan { border-left-color:var(--cyan); } .hk.org { border-left-color:var(--org); }
.sect { font-size:1.15rem; font-weight:800; margin:22px 0 10px 0; color:var(--text); }
</style>
"""


def _b64(name: str) -> str:
    p = ASSETS / name
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def _card(icon: str, label: str, value, sub: str = "", help: str = "", tone: str = "") -> str:
    q = f'<span class="q" title="{help}">?</span>' if help else ""
    s = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="hk {tone}"><div class="l"><span class="ic">{icon}</span>{label}{q}</div><div class="v">{value}</div>{s}</div>'


def _row(cards: list[str]):
    cols = st.columns(len(cards))
    for c, html in zip(cols, cards):
        with c:
            st.markdown(html, unsafe_allow_html=True)


def _go(section: str, page: str):
    st.session_state["nav_section"] = section
    st.session_state[f"nav_{section}"] = page


def render(data):
    m, shots, tm, totals, players, ev, seqs = data["matches"], data["shots"], data["tm"], data["totals"], data["players"], data["ev"], data["seqs"]
    st.markdown(_CSS % {}, unsafe_allow_html=True)

    tro, cov = _b64("trophy.jpg"), _b64("official_guide.jpg")
    tro_html = f'<img class="tro" src="data:image/jpeg;base64,{tro}" alt="FIFA World Cup trophy">' if tro else ""
    cov_html = f'<img class="cover" src="data:image/jpeg;base64,{cov}" alt="FIFA World Cup 2026 official guide">' if cov else ""
    st.markdown(
        f'<div class="hero">{tro_html}<div class="mid"><div class="eyebrow">USA · Canada · Mexico · 2026</div>'
        f'<h1>FIFA World Cup <span>2026</span><br>Analytics Dashboard</h1>'
        f'<p>Every match, shot and pass of the 48-team tournament: tactics, expected goals, player profiles and a predictor that is checked against what really happened.</p>'
        f'<div class="chips"><span>104 matches</span><span>48 teams</span><span>xG · xT · win probability</span><span>ML predictor</span></div></div>{cov_html}</div>',
        unsafe_allow_html=True)

    final = m[m.stage.astype(str) == "Final"].iloc[0]
    sh = shots[~shots.is_shootout]
    pages = sum(len(v) for k, v in NAV.items() if k != '🏠 Home') if NAV else 0

    st.markdown('<div class="sect">🏆 The tournament</div>', unsafe_allow_html=True)
    _row([
        _card("🏆", "Champion", final.winner, f"Final: {final.home_team} {int(final.home_goals)}–{int(final.away_goals)} {final.away_team}", "Winner of the final.", "gold"),
        _card("🏟️", "Matches", len(m), "12 groups + knockouts", "All matches from the group stage to the final."),
        _card("🌍", "Teams", len(set(m.home_team) | set(m.away_team)), "48-team format", "Distinct national teams that played."),
        _card("⚽", "Goals", f"{int(m.total_goals.sum()):,}", "in play, shoot-outs excluded", "In-play goals; penalty shoot-out kicks are not counted."),
        _card("📊", "Goals / match", f"{m.total_goals.mean():.2f}", f"{int(m.went_to_penalties.sum())} matches went to penalties", "Average in-play goals per match."),
    ])

    st.markdown('<div class="sect">🗂️ The data</div>', unsafe_allow_html=True)
    _row([
        _card("🎯", "Shots", f"{len(sh):,}", f"{sh.is_goal.mean() * 100:.1f}% scored", "Every shot with coordinates and xG (shoot-out kicks excluded).", "cyan"),
        _card("📈", "Total xG", f"{sh.xg.sum():,.0f}", f"vs {int(sh.is_goal.sum())} goals scored", "Expected goals: the sum of each shot's chance of scoring.", "cyan"),
        _card("🧑‍🤝‍🧑", "Players", f"{len(players):,}", "with club, age and value", "Players with profile data (club, age, height, market value).", "cyan"),
        _card("🗃️", "On-ball events", f"{len(ev):,}", "passes, tackles, duels…", "Event rows with pitch x/y coordinates.", "cyan"),
        _card("🔗", "Pass sequences", f"{len(seqs):,}", f"{int(seqs.shot_goal.sum())} ended in goals", "Possession chains detected from the event data.", "cyan"),
    ])

    top = totals.sort_values(["goals", "assists"], ascending=False).iloc[0]
    ast = totals.sort_values(["assists", "goals"], ascending=False).iloc[0]
    mm = m.assign(margin=(m.home_goals - m.away_goals).abs())
    bw = mm.sort_values(["margin", "total_goals"], ascending=False).iloc[0]
    hs = m.sort_values("total_goals", ascending=False).iloc[0]
    st.markdown('<div class="sect">⭐ Highlights</div>', unsafe_allow_html=True)
    _row([
        _card("👟", "Golden Boot", top.player_name, f"{top.national_team} · {int(top.goals)} goals", "Top scorer (assists break ties).", "org tall"),
        _card("🅰️", "Most assists", ast.player_name, f"{ast.national_team} · {int(ast.assists)} assists", "Player with the most assists.", "org tall"),
        _card("💥", "Biggest win", f"{int(bw.home_goals)}–{int(bw.away_goals)}", f"{bw.home_team} v {bw.away_team}", "Largest goal margin in a match.", "org tall"),
        _card("🔥", "Highest scoring", f"{int(hs.total_goals)} goals", f"{hs.home_team} {int(hs.home_goals)}–{int(hs.away_goals)} {hs.away_team}", "Match with the most goals.", "org tall"),
        _card("🧤", "Shoot-outs", int(m.went_to_penalties.sum()), "matches decided from the spot", "Matches level after extra time that went to penalties.", "org tall"),
    ])

    st.markdown('<div class="sect">📉 At a glance</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        order = ["Group Stage", "Round of 32", "Round of 16", "Quarter-Finals", "Semi-Finals", "Third Place", "Final"]
        g = m.assign(stage=m.stage.astype(str)).groupby("stage").agg(goals=("total_goals", "sum"), n=("match_key", "count")).reindex(order).dropna()
        fig = go.Figure(go.Bar(x=g.index, y=(g.goals / g.n).round(2), marker_color=viz.TEAM_A, text=(g.goals / g.n).round(2), textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Stage")
        fig.update_yaxes(title="Goals per match", range=[0, float((g.goals / g.n).max()) * 1.2])
        ui.plot(viz.style(fig, height=330, title="Goals per match by stage", legend=False), key="home_stage")
    with b:
        t = totals.sort_values(["goals", "assists"], ascending=False).head(10).iloc[::-1]
        fig = go.Figure(go.Bar(y=t.player_name + " (" + t.national_team + ")", x=t.goals, orientation="h", marker_color=viz.GOLD, text=t.goals.astype(int), textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Goals", range=[0, float(t.goals.max()) * 1.18])
        fig.update_yaxes(title="Player")
        ui.plot(viz.style(fig, height=330, title="Top 10 scorers", legend=False), key="home_scorers")

    st.markdown(f'<div class="sect">🚀 Explore {"all " + str(pages) + " pages" if pages else ""}</div>', unsafe_allow_html=True)
    quick = [("🏆 Tournament", "🏆 Tournament Overview"), ("🏆 Tournament", "🔮 Match Predictor"), ("🏟️ Matches & Tactics", "🏟️ Match Centre"), ("🔥 Pitch Atlas", "🔥 Heatmap Atlas"),
             ("🛡️ Teams & Squads", "⚖️ Head-to-Head"), ("👤 Players", "🧬 Player Profiling"), ("🏆 Tournament", "🏅 Awards & Best XI"), ("🏟️ Matches & Tactics", "🧮 xG Model Lab")]
    cols = st.columns(4)
    for i, (sec, pg) in enumerate(quick):
        with cols[i % 4]:
            st.button(pg, key=f"home_go_{i}", width="stretch", on_click=_go, args=(sec, pg))
    st.caption("Images: FIFA World Cup trophy and the official FIFA World Cup 2026 guide cover, supplied by the project owner – © FIFA / publisher; check the usage rights before publishing this dashboard publicly.")
