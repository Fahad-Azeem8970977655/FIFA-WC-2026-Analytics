"""Errors & turnovers: mistakes leading to shots/goals and costly possession losses."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


@st.cache_data(show_spinner=False)
def _link_turnovers(_ev, key="to"):
    """Link each error / failed pass / lost dribble to the opponent's next shot within 10 s."""
    ev = _ev[_ev.period_ord < 5].copy()
    ev["tk"] = ev.period_ord * 1e5 + ev.t
    shots = ev[ev.event_type == "shot"][["match_key", "team", "tk", "xg", "is_goal", "player_name", "x", "y"]].rename(
        columns={"team": "opp", "xg": "shot_xg", "is_goal": "shot_goal", "player_name": "shooter", "x": "shot_x", "y": "shot_y"})
    shots["tk2"] = shots.tk
    losses = ev[((ev.event_type == "pass") & ~ev.ok) | (ev.event_type == "error") | ((ev.event_type.isin(["dribble", "touch"])) & ~ev.ok)].copy()
    losses["opp"] = losses.opponent
    losses["kind"] = np.where(losses.event_type == "error", "Error", np.where(losses.event_type == "pass", "Failed pass", "Lost dribble / touch"))
    losses = losses.sort_values("tk")
    shots = shots.sort_values("tk")
    out = pd.merge_asof(losses, shots[["match_key", "opp", "tk", "shot_xg", "shot_goal", "shooter", "shot_x", "shot_y", "tk2"]], on="tk", by=["match_key", "opp"], direction="forward", tolerance=10)
    out["led_to_shot"] = out.tk2.notna()
    out["xg_conceded"] = out.shot_xg.fillna(0)
    out["shot_goal"] = out.shot_goal.fillna(False).astype(bool)
    return out.reset_index(drop=True)


def render(data):
    totals, ev = data["totals"], data["ev"]
    st.title("⚠️ Errors & Costly Turnovers")
    lt = _link_turnovers(ev)
    err = lt[lt.kind == "Error"]
    own_half = lt[(lt.x < 50) & (lt.kind != "Error")]
    ui.kpi_row([
        ("Recorded errors", len(err), f"{int(err.led_to_shot.sum())} led to a shot · {int(err.shot_goal.sum())} to a goal", True),
        ("Turnovers in own half", f"{len(own_half):,}", f"{own_half.led_to_shot.mean() * 100:.1f}% gave a shot within 10 s"),
        ("xG conceded from turnovers", f"{lt.xg_conceded.sum():.1f}", f"{int(lt.shot_goal.sum())} goals"),
        ("Goals from errors (provider)", int(totals.ss_error_lead_to_goal.sum()), f"{int(totals.ss_error_lead_to_shot.sum())} errors led to shots"),
    ])
    st.write("")
    t1, t2, t3 = st.tabs(["🗺️ Where mistakes happen", "👤 Players & teams", "🧤 Keepers & defenders"])
    with t1:
        c1, c2, c3 = st.columns([1.4, 1.2, 1.4])
        kinds = c1.multiselect("Type", ["Error", "Failed pass", "Lost dribble / touch"], default=["Error", "Failed pass"], key="er_kinds")
        only = c2.checkbox("Only those that led to a shot", True, key="er_only")
        team = c3.selectbox("Team (who made the mistake)", ["All teams"] + sorted(lt.team.unique()), key="er_team")
        d = lt[lt.kind.isin(kinds)]
        if only:
            d = d[d.led_to_shot]
        if team != "All teams":
            d = d[d.team == team]
        fig = viz.pitch(height=580, title="Possession lost (own attacking frame ▶) → shot conceded")
        viz.add_heat(fig, d.x, d.y, sigma=1.4, opacity=0.45)
        for kind, color in (("Error", viz.RED), ("Failed pass", viz.TEAM_B), ("Lost dribble / touch", viz.PURPLE)):
            s = d[d.kind == kind]
            if s.empty:
                continue
            fig.add_trace(go.Scatter(x=viz.tx(s.x), y=viz.ty(s.y), mode="markers", name=f"{kind} ({len(s)})",
                                     marker=dict(size=8 + s.xg_conceded * 40, color=color, opacity=0.8, line=dict(color="#0b1220", width=1), symbol="x" if kind == "Error" else "circle"),
                                     text=[f"<b>{r.player_name}</b> ({r.team}) · {int(r.minute)}'<br>{kind}" + (f"<br>→ {r.shooter} xG {r.shot_xg:.2f}{' GOAL' if r.shot_goal else ''}" if r.led_to_shot else "") for r in s.itertuples()],
                                     hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        a, b = st.columns([2.4, 1])
        with a:
            ui.plot(fig, key="er_map")
        with b:
            z = pd.cut(lt[lt.kind != "Error"].x, [-1, 20, 33.3, 50, 66.7, 100.1], labels=["Deep own third", "Own third", "Own half", "Opp half", "Final third"])
            g = lt[lt.kind != "Error"].assign(z=z).groupby("z", observed=True).agg(Turnovers=("x", "size"), Shot_pct=("led_to_shot", "mean"), xG=("xg_conceded", "sum")).reset_index()
            g["Shot_pct"] = (g.Shot_pct * 100).round(1)
            g["xG"] = g.xG.round(1)
            g.columns = ["Where lost", "Turnovers", "Shot within 10 s %", "xG conceded"]
            st.markdown("**Cost of losing the ball by zone**")
            st.dataframe(g, hide_index=True, width="stretch")
            st.caption("Losing it deep is far more dangerous – the closer to your own goal, the higher the chance of a shot.")
    with t2:
        pl = lt[lt.x < 50].groupby(["player_name", "team"]).agg(Turnovers=("x", "size"), Led_to_shot=("led_to_shot", "sum"), xG_conceded=("xg_conceded", "sum"), Errors=("kind", lambda s: int((s == "Error").sum()))).reset_index()
        pl = pl.merge(totals[["player_name", "national_team", "minutes", "ss_error_lead_to_shot", "ss_error_lead_to_goal", "ss_dispossessed", "ss_unsuccessful_touch"]].rename(columns={"national_team": "team"}), on=["player_name", "team"], how="left")
        pl = pl[pl.minutes >= 180]
        pl["xG conceded /90"] = pl.xG_conceded / pl.minutes * 90
        a, b = st.columns(2)
        with a:
            top = pl.sort_values("xG conceded /90", ascending=False).head(12)
            fig = go.Figure(go.Bar(y=(top.player_name + " (" + top.team + ")")[::-1], x=top["xG conceded /90"][::-1], orientation="h", marker_color=viz.RED))
            ui.plot(viz.style(fig, height=450, title="xG conceded from own-half turnovers /90 (≥ 180 min)", legend=False), key="er_pl")
        with b:
            tm_ = lt[lt.x < 50].groupby("team").agg(Turnovers=("x", "size"), Shots=("led_to_shot", "sum"), xG=("xg_conceded", "sum")).reset_index()
            tm_["Shot %"] = tm_.Shots / tm_.Turnovers * 100
            fig = px.scatter(tm_, x="Turnovers", y="xG", text="team", size="Shots", color="Shot %", color_continuous_scale="Sunset")
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=450, title="Teams: own-half turnovers vs xG conceded", legend=False), key="er_tm")
        st.dataframe(pl.sort_values("xG conceded /90", ascending=False).head(25)[["player_name", "team", "minutes", "Turnovers", "Led_to_shot", "xG_conceded", "Errors", "ss_error_lead_to_shot", "ss_error_lead_to_goal", "ss_dispossessed"]].round(2)
                     .rename(columns={"player_name": "Player", "team": "Team", "minutes": "Min", "Led_to_shot": "Led to shot", "xG_conceded": "xG conceded", "ss_error_lead_to_shot": "Errors→shot (prov.)", "ss_error_lead_to_goal": "Errors→goal (prov.)", "ss_dispossessed": "Dispossessed"}),
                     hide_index=True, width="stretch")
    with t3:
        t = totals[totals.position_group.isin(["GK", "DEF"]) & (totals.minutes >= 180)].copy()
        t["Errors→shot"] = t.ss_error_lead_to_shot.fillna(0)
        t["Errors→goal"] = t.ss_error_lead_to_goal.fillna(0)
        t["Pens conceded"] = t.ss_penalty_conceded.fillna(0)
        t["Dribbled past /90"] = t.fm_dribbled_past.fillna(0) / t.minutes * 90
        t["Challenges lost /90"] = t.ss_challenge_lost.fillna(0) / t.minutes * 90
        a, b = st.columns(2)
        with a:
            x = t.sort_values(["Errors→goal", "Errors→shot"], ascending=False).head(12)
            fig = go.Figure()
            fig.add_bar(y=(x.player_name + " (" + x.national_team + ")")[::-1], x=x["Errors→shot"][::-1], orientation="h", name="Errors → shot", marker_color=viz.TEAM_B)
            fig.add_bar(y=(x.player_name + " (" + x.national_team + ")")[::-1], x=x["Errors→goal"][::-1], orientation="h", name="Errors → goal", marker_color=viz.RED)
            fig.update_layout(barmode="stack")
            ui.plot(viz.style(fig, height=450, title="Defenders & keepers: errors leading to shots / goals"), key="er_def")
        with b:
            d = t[t.position_group == "DEF"].sort_values("Dribbled past /90", ascending=False).head(12)
            fig = go.Figure(go.Bar(y=(d.player_name + " (" + d.national_team + ")")[::-1], x=d["Dribbled past /90"][::-1], orientation="h", marker_color=viz.PURPLE))
            ui.plot(viz.style(fig, height=450, title="Defenders most often dribbled past (/90)", legend=False), key="er_dribbled")
