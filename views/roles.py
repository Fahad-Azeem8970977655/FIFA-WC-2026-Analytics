"""Player Roles: spatial role detection from tracking-style heat points."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz


@st.cache_data(show_spinner="Detecting roles from heat-map positions…")
def _roles(_heat, _totals, key="roles"):
    h = _heat.dropna(subset=["player_key"])
    g = h.groupby("player_key").agg(avg_x=("x", "mean"), avg_y=("y", "mean"), sd_x=("x", "std"), sd_y=("y", "std"), n=("x", "size"),
                                    ft=("x", lambda s: (s >= 66.7).mean() * 100), own=("x", lambda s: (s < 33.3).mean() * 100),
                                    central=("y", lambda s: s.between(36.5, 63.5).mean() * 100), wide=("y", lambda s: ((s < 20.4) | (s > 79.6)).mean() * 100)).reset_index()
    t = _totals[["player_key", "player_name", "national_team", "position_group", "minutes", "rating_avg", "goals", "assists", "xg", "xa", "passes_completed", "shots", "fm_tackles", "fm_interceptions", "xt"]]
    d = g.merge(t, on="player_key")
    d = d[(d.minutes >= 180) & (d.n >= 150)].copy()
    d["wideness"] = (d.avg_y - 50).abs() / 50 * 100
    d["side"] = np.where(d.avg_y < 50, "Right", "Left")
    roles = []
    for pos, grp in d.groupby("position_group"):
        w_hi, x_hi, x_lo = grp.wideness.quantile(0.60), grp.avg_x.quantile(0.65), grp.avg_x.quantile(0.35)
        for r in grp.itertuples():
            wide = r.wideness >= w_hi
            if pos == "GK":
                role = "Sweeper-keeper" if r.avg_x >= grp.avg_x.quantile(0.6) else "Goalkeeper"
            elif pos == "DEF":
                role = ("Attacking full-back / wing-back" if r.avg_x >= x_hi else "Full-back") if wide else ("Ball-playing centre-back" if r.avg_x >= x_hi else "Stopper centre-back")
            elif pos == "MID":
                role = ("Wide midfielder / winger" if r.avg_x >= x_hi else "Wide midfielder") if wide else ("Advanced playmaker" if r.avg_x >= x_hi else "Holding midfielder" if r.avg_x <= x_lo else "Box-to-box midfielder")
            else:
                role = ("Wide forward / winger" if wide else ("Poacher / target forward" if r.avg_x >= x_hi else "Deep-lying forward / false nine"))
            roles.append((r.Index, role))
    d["role"] = pd.Series(dict(roles))
    return d


def render(data):
    d = _roles(data["heat"], data["totals"])
    st.title("🧭 Player Roles")
    st.caption("Roles are detected from where each player actually spends time (tracking-style heat points): average position, width, depth and zone shares, "
               "relative to other players of the same position group. Players need ≥ 180 min.")
    ui.kpi_row([("Players profiled", len(d), f"{d.role.nunique()} roles", True), ("Most common role", d.role.value_counts().index[0], f"{d.role.value_counts().iloc[0]} players"),
                ("Widest player", d.sort_values("wideness").iloc[-1].player_name, f"{d.wideness.max():.0f}% off-centre"), ("Highest average position", d.sort_values("avg_x").iloc[-1].player_name, f"x = {d.avg_x.max():.0f}")])
    st.write("")
    t1, t2, t3 = st.tabs(["🗺️ Role map", "📋 Role profiles", "🔎 Find a player's role & twins"])
    with t1:
        roles = sorted(d.role.unique())
        sel = st.multiselect("Roles shown", roles, default=roles[:4], key="ro_sel")
        x = d[d.role.isin(sel)]
        fig = viz.pitch(height=620, title="Average positions by role (all attack ▶)")
        pal = [viz.TEAM_A, viz.TEAM_B, viz.GREEN, viz.PURPLE, viz.GOLD, viz.PINK, viz.BLUE, viz.RED, viz.SLATE, "#14b8a6", "#a3e635"]
        for i, role in enumerate(sel):
            s = x[x.role == role]
            fig.add_trace(go.Scatter(x=viz.tx(s.avg_x), y=viz.ty(s.avg_y), mode="markers", name=f"{role} ({len(s)})", marker=dict(size=11, color=pal[i % len(pal)], line=dict(color="#0b1220", width=1), opacity=0.9),
                                     text=[f"<b>{r.player_name}</b> ({r.national_team})<br>{role}<br>{int(r.minutes)} min · rating {r.rating_avg:.2f}" for r in s.itertuples()], hovertemplate="%{text}<extra></extra>"))
        viz.attack_arrow(fig)
        ui.plot(fig, key="ro_map")
    with t2:
        g = d.groupby(["position_group", "role"]).agg(Players=("player_key", "size"), AvgX=("avg_x", "mean"), Wide=("wideness", "mean"), Rating=("rating_avg", "mean"),
                                                      Goals90=("goals", lambda s: 0), xT=("xt", "mean")).reset_index()
        per90 = d.assign(g90=d.goals / d.minutes * 90, a90=d.assists / d.minutes * 90, sh90=d.shots / d.minutes * 90, tk90=(d.fm_tackles.fillna(0) + d.fm_interceptions.fillna(0)) / d.minutes * 90, p90=d.passes_completed / d.minutes * 90)
        pr = per90.groupby("role")[["g90", "a90", "sh90", "tk90", "p90"]].mean().round(2)
        out = g.drop(columns="Goals90").merge(pr, left_on="role", right_index=True)
        out = out.round(2).rename(columns={"position_group": "Pos", "role": "Role", "AvgX": "Avg x", "Wide": "Wideness", "g90": "Goals/90", "a90": "Assists/90", "sh90": "Shots/90", "tk90": "Tackles+Int/90", "p90": "Passes/90"})
        st.dataframe(out.sort_values(["Pos", "Players"], ascending=[True, False]), hide_index=True, width="stretch", height=420)
        fig = px.box(d, x="role", y="rating_avg", color="position_group", points="all", hover_name="player_name")
        fig.update_xaxes(title=None, tickangle=-30)
        ui.plot(viz.style(fig, height=430, title="Ratings by role"), key="ro_box")
    with t3:
        c1, c2 = st.columns([1.2, 2])
        teams = sorted(d.national_team.unique())
        team = c1.selectbox("Team", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="ro_team")
        sq = d[d.national_team == team].sort_values("minutes", ascending=False)
        pk = c2.selectbox("Player", sq.player_key.tolist(), format_func=dict(zip(sq.player_key, sq.player_name + " · " + sq.role)).get, key="ro_player")
        r = d[d.player_key == pk].iloc[0]
        a, b = st.columns([1.5, 1])
        with a:
            fig = viz.pitch(height=470, title=f"{r.player_name} – detected role: {r.role}")
            hp = data["heat"][data["heat"].player_key == pk]
            viz.add_heat(fig, hp.x, hp.y, sigma=1.4, opacity=0.9)
            viz.avg_marker(fig, hp.x, hp.y)
            viz.attack_arrow(fig)
            ui.plot(fig, key="ro_heat")
        with b:
            ui.kpi("Role", r.role, f"{r.position_group} · {r.side} side", True)
            st.write("")
            ui.kpi("Position", f"x {r.avg_x:.0f} · y {r.avg_y:.0f}", f"spread x {r.sd_x:.0f} / y {r.sd_y:.0f}")
            st.write("")
            ui.kpi("Zone shares", f"{r.ft:.0f}% final third", f"{r.central:.0f}% central · {r.wide:.0f}% wide")
        feats = ["avg_x", "avg_y", "sd_x", "sd_y", "ft", "own", "central", "wide", "xt", "passes_completed", "shots", "fm_tackles"]
        pool = d[d.position_group == r.position_group]
        X = pool[feats].astype(float).fillna(0)
        X = X.assign(avg_y=(X.avg_y - 50).abs())
        Z = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy()
        zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
        i = list(pool.player_key).index(pk)
        sim = zn @ zn[i]
        near = [j for j in np.argsort(-sim) if j != i][:8]
        st.markdown("**Role twins** – players who occupy the pitch and contribute in the most similar way")
        st.dataframe(pd.DataFrame({"Player": pool.player_name.iloc[near].values, "Team": pool.national_team.iloc[near].values, "Role": pool.role.iloc[near].values,
                                   "Similarity %": (sim[near] * 100).round(0), "Rating": pool.rating_avg.iloc[near].round(2).values}), hide_index=True, width="stretch")
