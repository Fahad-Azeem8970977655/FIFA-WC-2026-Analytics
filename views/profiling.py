"""Player Profiling: percentile report card, strengths/weaknesses and data-driven archetypes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.metrics import GROUP_COLORS, PROFILE_GROUPS, all_metrics, kmeans, per90_frame, percentile_table


@st.cache_data(show_spinner=False)
def _frame(totals):
    return per90_frame(totals)


@st.cache_data(show_spinner=False)
def _archetypes(frame: pd.DataFrame, pos: str, k: int, min_minutes: int = 180):
    pool = frame[(frame.position_group == pos) & (frame.minutes >= min_minutes)].reset_index(drop=True)
    labels = [m[1] for m in all_metrics() if m[1] not in ("Goals",)]
    X = pool[labels].astype(float)
    X = X.fillna(X.median())
    Z = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy()
    lab, cent = kmeans(Z, k)
    names = []
    for j in range(k):
        order = np.argsort(-cent[j])[:2]
        low = np.argsort(cent[j])[0]
        names.append(f"{labels[order[0]]} + {labels[order[1]]}")
    pool["cluster"] = lab
    pool["archetype"] = [f"A{c + 1} · {names[c]}" for c in lab]
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc = Z @ Vt[:2].T
    pool["pc1"], pool["pc2"] = pc[:, 0], pc[:, 1]
    return pool, labels, cent, names


def render(data):
    totals, players = data["totals"], data["players"]
    st.title("🧬 Player Profiling")
    frame = _frame(totals)
    t1, t2 = st.tabs(["🪪 Report card", "🧩 Archetypes"])
    with t1:
        c1, c2 = st.columns([1.2, 2])
        outfield = totals[totals.position_group != "GK"]
        teams = sorted(outfield.national_team.unique())
        team = c1.selectbox("Team", teams, index=teams.index("Argentina") if "Argentina" in teams else 0, key="pr_team")
        sq = outfield[outfield.national_team == team].sort_values("minutes", ascending=False)
        lab = {r.player_key: f"{r.player_name} · {r.position_group} · {int(r.minutes)} min" for r in sq.itertuples()}
        pk = c2.selectbox("Player", list(lab), format_func=lab.get, key="pr_player")
        row = sq[sq.player_key == pk].iloc[0]
        info = players[players.player_key == pk].iloc[0]
        pt = percentile_table(frame, pk)
        grp = pt.groupby("group").pct.mean().reindex(list(PROFILE_GROUPS))

        top_group = grp.idxmax()
        st.markdown(
            f"<div class='scoreboard'><div class='meta'>{info.national_team} · {info.primary_position} · {info.club}</div>"
            f"<div class='row'><div class='team' style='text-align:center'>{row.player_name}</div></div>"
            f"<div class='pens'>age {info.age_at_tournament_start:.0f} · {int(info.height_cm)} cm · {info.preferred_foot} foot · "
            f"€{info.market_value_eur / 1e6:.1f}M · {int(row.minutes)} min · rating {row.rating_avg:.2f} · standout area: <b>{top_group}</b></div></div>", unsafe_allow_html=True)

        a, b = st.columns([1, 1.25])
        with a:
            ui.plot(viz.radar(list(grp.index), [round(v) for v in grp.fillna(0)], row.player_name, viz.TEAM_A, height=420), key="pr_radar")
            st.caption(f"Average percentile per skill area versus all {row.position_group}s with ≥ 180 min.")
        with b:
            d = pt.sort_values("pct")
            fig = go.Figure(go.Bar(x=d.pct, y=d.metric, orientation="h", marker=dict(color=[GROUP_COLORS[g] for g in d.group]),
                                   text=[f"{v:.0f}" for v in d.pct], textposition="outside", customdata=np.c_[d.value, d.group],
                                   hovertemplate="%{y} (%{customdata[1]})<br>value %{customdata[0]:.2f}<br>percentile %{x:.0f}<extra></extra>"))
            fig.update_xaxes(range=[0, 108], title="Percentile")
            ui.plot(viz.style(fig, height=max(420, 20 * len(d)), title="Full metric percentiles", legend=False), key="pr_bars")
        s1, s2 = st.columns(2)
        best = pt.sort_values("pct", ascending=False).head(5)
        worst = pt.sort_values("pct").head(5)
        with s1:
            st.markdown("**💪 Strengths**")
            for r in best.itertuples():
                st.markdown(f"<div class='goalline'><span class='min' style='color:#22d3a6'>{r.pct:.0f}</span><div><b>{r.metric}</b> <span class='sub'>{r.group} · {r.value:.2f}</span></div></div>", unsafe_allow_html=True)
        with s2:
            st.markdown("**🔻 Development areas**")
            for r in worst.itertuples():
                st.markdown(f"<div class='goalline'><span class='min' style='color:#f87171'>{r.pct:.0f}</span><div><b>{r.metric}</b> <span class='sub'>{r.group} · {r.value:.2f}</span></div></div>", unsafe_allow_html=True)
        # pitch: where he acts
        ev = data["ev"]
        e = ev[ev.player_key == pk]
        c1, c2 = st.columns(2)
        with c1:
            fig = viz.pitch(height=400, title="Where he plays – touch zones")
            t = e[e.event_type.isin(["pass", "touch", "dribble", "shot", "tackle", "interception", "recovery"])]
            viz.add_heat(fig, t.x, t.y, sigma=1.2)
            viz.attack_arrow(fig)
            ui.plot(fig, key="pr_heat")
        with c2:
            fig = viz.pitch(height=400, title="Most valuable passes (xT)")
            p = e[(e.event_type == "pass") & e.ok].nlargest(20, "xt")
            viz.add_pass_layer(fig, p, mode="By xT added", width=2.4)
            viz.attack_arrow(fig)
            ui.plot(fig, key="pr_xt")

    with t2:
        c1, c2, c3 = st.columns([1, 1, 2])
        pos = c1.selectbox("Position group", ["FWD", "MID", "DEF"], key="ar_pos")
        k = c2.slider("Number of archetypes", 3, 8, 5, key="ar_k")
        pool, labels, cent, names = _archetypes(frame, pos, k)
        fig = px.scatter(pool, x="pc1", y="pc2", color="archetype", hover_name="player_name", hover_data=["national_team", "minutes"], size=np.sqrt(pool.minutes), size_max=14)
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        a, b = st.columns([1.6, 1])
        with a:
            ui.plot(viz.style(fig, height=520, title=f"{pos} archetype map (PCA of per-90 profile)"), key="ar_map")
        with b:
            summ = pool.groupby("archetype").agg(Players=("player_key", "size"), Rating=("rating_avg", "mean")).reset_index()
            summ["Rating"] = summ.Rating.round(2)
            ex = pool.sort_values("minutes", ascending=False).groupby("archetype").player_name.apply(lambda s: ", ".join(s.head(4)))
            summ["Examples"] = summ.archetype.map(ex)
            st.dataframe(summ.rename(columns={"archetype": "Archetype"}), hide_index=True, width="stretch", height=300)
            sel = st.selectbox("Inspect archetype", sorted(pool.archetype.unique()), key="ar_sel")
            j = int(sel.split(" ")[0][1:]) - 1
            top = pd.Series(cent[j], index=labels).sort_values(ascending=False)
            fig = go.Figure(go.Bar(x=pd.concat([top.head(5), top.tail(3)]).values, y=pd.concat([top.head(5), top.tail(3)]).index, orientation="h",
                                   marker_color=["#22d3a6"] * 5 + ["#f87171"] * 3))
            fig.update_yaxes(autorange="reversed")
            ui.plot(viz.style(fig, height=280, title="Defining traits (z-score)", legend=False), key="ar_traits")
        st.dataframe(pool[pool.archetype == sel].sort_values("rating_avg", ascending=False)[["player_name", "national_team", "club", "minutes", "rating_avg"]]
                     .rename(columns={"player_name": "Player", "national_team": "Team", "club": "Club", "minutes": "Min", "rating_avg": "Rating"}).round(2), hide_index=True, width="stretch")
        st.caption("Archetypes come from k-means on z-scored per-90 metrics within the position group (players with ≥ 180 min).")
