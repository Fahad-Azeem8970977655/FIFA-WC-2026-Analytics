"""Chance creation: shot-creating actions, xG chain / build-up, creator pairs, passing motifs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import pagerank


def render(data):
    sca, scap, chain, motifs, totals = data["sca"], data["sca_players"], data["chain"], data["motifs"], data["totals"]
    st.title("🧱 Chance Creation")
    st.caption("Shot-creating actions (SCA) = the two successful passes or dribbles directly before a shot; GCA = the same before a goal. "
               "xGChain credits every player in a shot's possession with its xG; xGBuildup excludes the shooter and final passer.")
    ui.kpi_row([
        ("Shots analysed", f"{len(sca):,}", f"{int(sca.is_goal.sum())} goals", True),
        ("With a creating pass", f"{sca.c1_player.notna().mean() * 100:.0f}%", "at least one action before the shot"),
        ("Two-action chances", f"{sca.c2_player.notna().mean() * 100:.0f}%", "SCA1 + SCA2 available"),
        ("Key-pass shots", f"{sca.c1_key.fillna(False).mean() * 100:.0f}%", "preceded by a key pass"),
    ])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["🏅 Creators", "🗺️ Creation map", "🤝 Creator → finisher", "🔗 Passing motifs"])
    with t1:
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.3, 1.4, 1.4])
            pos = c1.multiselect("Position", ["FWD", "MID", "DEF"], default=["FWD", "MID", "DEF"], key="cr_pos")
            minutes = c2.slider("Min. minutes", 0, 540, 180, 30, key="cr_min")
            metric = c3.selectbox("Rank by", ["SCA", "GCA", "SCA /90", "xG_created"], key="cr_metric")
        d = scap[scap.position_group.isin(pos) & (scap.minutes >= minutes)].sort_values(metric, ascending=False)
        a, b = st.columns([1.2, 1])
        with a:
            top = d.head(15)
            fig = go.Figure()
            fig.add_bar(y=(top.player + " (" + top.team + ")")[::-1], x=top.SCA[::-1], orientation="h", name="SCA", marker_color=viz.TEAM_A)
            fig.add_bar(y=(top.player + " (" + top.team + ")")[::-1], x=top.GCA[::-1], orientation="h", name="GCA", marker_color=viz.GOLD)
            fig.update_layout(barmode="group")
            ui.plot(viz.style(fig, height=520, title="Shot- and goal-creating actions"), key="cr_bar")
        with b:
            x = chain.merge(totals[["player_name", "national_team", "minutes", "position_group"]].rename(columns={"national_team": "team"}), on=["player_name", "team"], how="left")
            x = x[(x.minutes >= minutes) & x.position_group.isin(pos)]
            fig = px.scatter(x, x="xGBuildup", y="xGChain", hover_name="player_name", hover_data=["team", "minutes"], color="position_group", size=np.sqrt(x.minutes))
            ui.plot(viz.style(fig, height=520, title="xGChain vs xGBuildup (hidden contributors sit low-right)"), key="cr_chain")
        t = d.head(25)[["player", "team", "position_group", "minutes", "SCA", "GCA", "SCA /90", "xG_created"]].round(2)
        t.columns = ["Player", "Team", "Pos", "Min", "SCA", "GCA", "SCA /90", "xG created"]
        st.dataframe(t, hide_index=True, width="stretch", height=360)
        st.download_button("⬇️ Download creator table (CSV)", d.round(3).to_csv(index=False).encode(), "wc2026_sca.csv", "text/csv")
    with t2:
        c1, c2, c3 = st.columns(3)
        team = c1.selectbox("Team", ["All teams"] + sorted(sca.team.unique()), key="cr_team")
        kind = c2.radio("Show", ["Final pass (SCA1)", "Second-last action (SCA2)", "Goals only"], horizontal=True, key="cr_kind")
        mode = c3.selectbox("Colour by", ["Shot xG", "Goal vs no goal"], key="cr_color")
        d = sca if team == "All teams" else sca[sca.team == team]
        if kind == "Goals only":
            d = d[d.is_goal]
        col = "c2" if kind.startswith("Second") else "c1"
        d = d[d[f"{col}_x"].notna() & d[f"{col}_ex"].notna()] if f"{col}_ex" in d else d.iloc[0:0]
        fig = viz.pitch(height=580)
        groups = [("Goal", viz.GOLD, d[d.is_goal]), ("xG ≥ 0.2", viz.TEAM_B, d[~d.is_goal & (d.xg >= 0.2)]), ("xG 0.08–0.2", viz.TEAM_A, d[~d.is_goal & (d.xg >= 0.08) & (d.xg < 0.2)]), ("xG < 0.08", "#64748b", d[~d.is_goal & (d.xg < 0.08)])]
        if mode == "Goal vs no goal":
            groups = [("Goal", viz.GOLD, d[d.is_goal]), ("No goal", viz.TEAM_A, d[~d.is_goal])]
        for lbl, colr, g in groups:
            if g.empty:
                continue
            hov = [f"<b>{r[f'{col}_player']}</b> → {r.shooter}<br>{int(r.minute)}' · {r.team}<br>shot xG {r.xg:.2f}" for _, r in g.iterrows()]
            viz._arrow_group(fig, viz.tx(g[f"{col}_x"]), viz.ty(g[f"{col}_y"]), viz.tx(g[f"{col}_ex"]), viz.ty(g[f"{col}_ey"]), colr, f"{lbl} ({len(g)})", hov, width=1.6 if lbl != "Goal" else 3, opacity=0.7 if lbl != "Goal" else 1)
        viz.attack_arrow(fig)
        a, b = st.columns([2.4, 1])
        with a:
            ui.plot(fig, key="cr_map")
        with b:
            e = d[d[f"{col}_ex"].notna()]
            wide = (e[f"{col}_y"].sub(50).abs() > 30).mean() * 100 if len(e) else 0
            ui.kpi("Chances shown", len(d), f"{d.is_goal.sum()} goals · xG {d.xg.sum():.1f}", True)
            st.write("")
            ui.kpi("From wide areas", f"{wide:.0f}%", "creating action starts in outer 20%")
            st.write("")
            ui.kpi("Avg creating-pass length", f"{np.hypot((e[f'{col}_ex'] - e[f'{col}_x']) * 1.05, (e[f'{col}_ey'] - e[f'{col}_y']) * 0.68).mean():.0f} m" if len(e) else "–", "")
    with t3:
        pairs = sca[sca.c1_player.notna()].groupby(["team", "c1_player", "shooter"]).agg(Chances=("xg", "size"), Goals=("is_goal", "sum"), xG=("xg", "sum")).reset_index()
        pairs = pairs[pairs.c1_player != pairs.shooter].sort_values(["Goals", "xG"], ascending=False)
        pairs["xG"] = pairs.xG.round(2)
        pairs.columns = ["Team", "Creator", "Finisher", "Chances", "Goals", "xG"]
        st.markdown("**Most productive creator → finisher partnerships**")
        st.dataframe(pairs.head(30), hide_index=True, width="stretch", height=420)
        team = st.selectbox("Team network", sorted(sca.team.unique()), key="cr_ptm")
        pp = pairs[pairs.Team == team].head(12)
        fig = go.Figure(go.Bar(y=(pp.Creator + " → " + pp.Finisher)[::-1], x=pp.xG[::-1], orientation="h", marker_color=viz.GOLD, text=pp.Goals[::-1].astype(str) + " G", textposition="outside"))
        ui.plot(viz.style(fig, height=380, title=f"{team} – xG from creator → finisher links", legend=False), key="cr_pairs")
    with t4:
        team = st.selectbox("Team", sorted(motifs.team.unique()), key="cr_mteam")
        m = motifs[motifs.team == team]
        c1, c2 = st.columns(2)
        with c1:
            ch = m.groupby(["A", "B", "C"]).size().reset_index(name="n").sort_values("n", ascending=False)
            ch["Chain"] = ch.A + " → " + ch.B + " → " + ch.C
            st.markdown("**Most frequent 3-player passing chains**")
            st.dataframe(ch.head(12)[["Chain", "n"]].rename(columns={"n": "Times"}), hide_index=True, width="stretch")
            gg = m[m.A == m.C].groupby(["A", "B"]).size().reset_index(name="n").sort_values("n", ascending=False)
            gg["Give-and-go"] = gg.A + " ⇄ " + gg.B
            st.markdown("**One-twos / give-and-goes (A → B → A)**")
            st.dataframe(gg.head(8)[["Give-and-go", "n"]].rename(columns={"n": "Times"}), hide_index=True, width="stretch")
        with c2:
            ev = data["ev"]
            p = ev[(ev.team == team) & (ev.event_type == "pass") & ev.ok & ev.recipient.notna()].groupby(["player_name", "recipient"]).size().reset_index(name="n")
            p.columns = ["A", "B", "n"]
            pr = pagerank(p).sort_values(ascending=False).head(12)
            fig = go.Figure(go.Bar(y=pr.index[::-1], x=pr.values[::-1] * 100, orientation="h", marker_color=viz.TEAM_A))
            ui.plot(viz.style(fig, height=330, title="Passing hubs (PageRank on the pass network)", legend=False), key="cr_pr")
            tri = m.assign(k=m.apply(lambda r: tuple(sorted({r.A, r.B, r.C})), axis=1))
            tri = tri[tri.k.map(len) == 3].groupby("k").size().sort_values(ascending=False).head(6)
            st.markdown("**Most-used triangles** (any order)")
            st.dataframe(pd.DataFrame({"Triangle": [" · ".join(k) for k in tri.index], "Times": tri.values}), hide_index=True, width="stretch")
