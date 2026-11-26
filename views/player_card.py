"""Player Pitch Card – six pitch panels (heat, passes, creation, shots, defending, turnovers) for any player."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.metrics import per90_frame, percentile_table


@st.cache_data(show_spinner=False)
def _frame(_totals, key="pc"):
    return per90_frame(_totals)


def _panels(e: pd.DataFrame, sh: pd.DataFrame, name: str, h=400) -> list[tuple[str, go.Figure]]:
    out = []
    t = e[e.event_type.isin(["pass", "touch", "dribble", "shot", "tackle", "interception", "recovery"])]
    f = viz.pitch(height=h, title="1 · Activity heat-map")
    viz.add_heat(f, t.x, t.y, sigma=1.2, opacity=0.9); viz.avg_marker(f, t.x, t.y); viz.attack_arrow(f)
    out.append(("Activity heat-map", f))

    p = e[(e.event_type == "pass") & e.end_x.notna()]
    f = viz.pitch(height=h, title=f"2 · Passes ({len(p)}) – direction")
    viz.add_pass_layer(f, p[p.ok], mode="By direction", width=1.4, opacity=0.7, max_passes=350); viz.attack_arrow(f)
    out.append(("Passes by direction", f))

    cr = p[p.is_key_pass | p.is_assist | (p.xt.fillna(0) >= 0.05)]
    f = viz.pitch(height=h, title=f"3 · Creative passes ({len(cr)}) – xT")
    viz.add_pass_layer(f, cr, mode="By pass type", width=2.6, opacity=0.9); viz.attack_arrow(f)
    out.append(("Creative passes", f))

    f = viz.pitch(height=h, half=True, title=f"4 · Shots ({len(sh)})")
    viz.add_shot_layer(f, sh, lines=True); viz.attack_arrow(f)
    out.append(("Shots", f))

    d = e[e.event_type.isin(["tackle", "interception", "recovery", "clearance", "aerial"])]
    f = viz.pitch(height=h, title=f"5 · Defensive actions ({len(d)})")
    cmap = {"tackle": viz.TEAM_B, "interception": viz.TEAM_A, "recovery": viz.GREEN, "clearance": viz.GOLD, "aerial": viz.PURPLE}
    for k, sub in d.groupby("event_type"):
        f.add_trace(go.Scatter(x=viz.tx(sub.x), y=viz.ty(sub.y), mode="markers", name=f"{k.title()} ({len(sub)})",
                               marker=dict(size=9, color=cmap[k], symbol=np.where(sub.ok, "circle", "x").tolist(), opacity=0.85, line=dict(color="#0b1220", width=0.5)),
                               text=[f"{int(r.minute)}' · {'won' if r.ok else 'lost'}" for r in sub.itertuples()], hovertemplate="%{text}<extra></extra>"))
    viz.attack_arrow(f)
    out.append(("Defensive actions", f))

    lost = p[~p.ok]
    dr = e[(e.event_type.isin(["dribble", "touch"])) & ~e.ok]
    f = viz.pitch(height=h, title=f"6 · Turnovers ({len(lost) + len(dr)})")
    viz.add_pass_layer(f, lost, mode="By outcome", width=1.5, opacity=0.8, max_passes=300)
    f.add_trace(go.Scatter(x=viz.tx(dr.x), y=viz.ty(dr.y), mode="markers", name=f"Lost dribble/touch ({len(dr)})", marker=dict(size=9, color=viz.PURPLE, symbol="x")))
    viz.attack_arrow(f)
    out.append(("Turnovers", f))
    return out


def _card_html(title, sub, kpis, panels) -> str:
    blocks, first = [], True
    for t, fg in panels:
        fg.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220", height=380)
        blocks.append(f"<div class='card'><h3>{html.escape(t)}</h3>" + fg.to_html(full_html=False, include_plotlyjs="cdn" if first else False, config={"displayModeBar": False}) + "</div>")
        first = False
    k = "".join(f"<div class='k'><div class='l'>{html.escape(a)}</div><div class='v'>{html.escape(str(b))}</div></div>" for a, b in kpis)
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>
body{{background:#0b1220;color:#e6edf7;font-family:Inter,Segoe UI,Arial,sans-serif;margin:auto;padding:22px;max-width:1250px}}
.hero{{background:linear-gradient(145deg,#111a2e,#0e1730);border:1px solid #223;border-radius:16px;padding:20px;margin-bottom:14px}} .sub{{color:#8fa3bf}}
.kp{{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}} .k{{background:#15213a;border-radius:10px;padding:8px 14px}} .l{{color:#8fa3bf;font-size:11px;text-transform:uppercase}} .v{{font-weight:800;font-size:20px}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}} .card{{background:#111a2e;border:1px solid #1e2b45;border-radius:12px;padding:10px}} h3{{margin:0 0 4px 0;color:#22d3ee;font-size:14px}}
</style></head><body><div class='hero'><h1 style='margin:0'>{html.escape(title)}</h1><div class='sub'>{html.escape(sub)}</div><div class='kp'>{k}</div></div>
<div class='grid'>{''.join(blocks)}</div><div class='sub' style='margin-top:12px'>WC 2026 Analytics · Player Pitch Card</div></body></html>"""


def render(data):
    totals, ev, shots, pm = data["totals"], data["ev"], data["shots"], data["pm"]
    st.title("🪪 Player Pitch Card")
    st.caption("A one-screen scouting card: six pitch panels with heat-map, pass arrows, creation, shots, defending and turnovers for any player – tournament-wide or a single match.")
    c1, c2, c3 = st.columns([1.2, 2, 1.6])
    teams = sorted(totals.national_team.dropna().unique())
    team = c1.selectbox("Team", teams, index=teams.index("Argentina") if "Argentina" in teams else 0, key="pc_team")
    sq = totals[(totals.national_team == team) & (totals.minutes > 0)].sort_values("minutes", ascending=False)
    lab = {r.player_key: f"{r.player_name} · {r.position_group} · {int(r.minutes)} min" for r in sq.itertuples()}
    pk = c2.selectbox("Player", list(lab), format_func=lab.get, key="pc_player")
    row = sq[sq.player_key == pk].iloc[0]
    e = ev[(ev.player_key == pk) & (ev.period_ord < 5)]
    sh = shots[(shots.player_key == pk) & ~shots.is_shootout]
    mats = sorted(e.match_key.unique())
    pick = c3.selectbox("Matches", ["All matches"] + mats, key="pc_match")
    if pick != "All matches":
        e, sh = e[e.match_key == pick], sh[sh.match_key == pick]
    pass_e = e[e.event_type == "pass"]
    kp = [("Minutes", int(row.minutes)), ("Goals / Assists", f"{int(row.goals)} / {int(row.assists)}"), ("xG / xA", f"{row.xg:.2f} / {row.xa:.2f}"),
          ("Passes", f"{len(pass_e)} ({pass_e.ok.mean() * 100:.0f}%)" if len(pass_e) else "0"), ("xT added", f"{e.xt.sum():.2f}"), ("Rating", f"{row.rating_avg:.2f}")]
    ui.kpi_row([(a, b, "", i == 0) for i, (a, b) in enumerate(kp)])
    chips = ""
    if row.position_group != "GK":
        pt = percentile_table(_frame(totals), pk)
        top = pt.sort_values("pct", ascending=False).head(4)
        chips = " ".join(f"<span class='pill green'>{r.metric} · {r.pct:.0f}th</span>" for r in top.itertuples())
        st.markdown(f"**Strengths vs {row.position_group}s:** {chips}", unsafe_allow_html=True)
    st.write("")
    if e.empty:
        st.info("No events for this selection.")
        return
    panels = _panels(e, sh, row.player_name)
    for r in range(2):
        cols = st.columns(3)
        for c, (title, fig) in zip(cols, panels[r * 3:(r + 1) * 3]):
            with c:
                ui.plot(fig, key=f"pc_{r}_{title}_{pk}_{pick}")
    if st.button("📄 Build shareable card (HTML)", key="pc_build"):
        sub = f"{row.national_team} · {row.position_group} · {'All matches' if pick == 'All matches' else pick}"
        st.session_state["pc_html"] = (pk, pick, _card_html(row.player_name, sub, kp, _panels(e, sh, row.player_name, 380)))
    rep = st.session_state.get("pc_html")
    if rep and rep[0] == pk and rep[1] == pick:
        st.download_button("⬇️ Download player card (HTML)", rep[2].encode("utf-8"), f"{row.player_name.replace(' ', '_')}_card.html", "text/html", key="pc_dl")
