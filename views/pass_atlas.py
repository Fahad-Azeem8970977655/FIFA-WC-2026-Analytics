"""Pass Arrow Atlas – every pass drawn as an arrow with powerful filters, receiving maps and zone-to-zone lanes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from views.pitch_common import scope

TYPES = ["Progressive", "Key pass / assist", "Into final third", "Into penalty box", "Long ball (≥ 30 m)", "Switch of play", "Through the middle", "Backward / recycling"]


def _filter(p: pd.DataFrame, outcome, dirs, length, xt_min, types, region):
    if outcome == "Completed":
        p = p[p.ok]
    elif outcome == "Failed":
        p = p[~p.ok]
    p = p[p.pass_dir.isin(dirs) & p.pass_len.between(*length)]
    if xt_min > 0:
        p = p[p.xt.fillna(-1) >= xt_min]
    x0, x1, y0, y1 = region
    p = p[p.x.between(x0, x1) & p.y.between(y0, y1)]
    if types:
        m = np.zeros(len(p), dtype=bool)
        dy = (p.end_y - p.y).abs() * 0.68
        for t in types:
            if t == "Progressive":
                m |= p.progressive.to_numpy()
            elif t == "Key pass / assist":
                m |= (p.is_key_pass | p.is_assist).to_numpy()
            elif t == "Into final third":
                m |= ((p.x < 66.7) & (p.end_x >= 66.7) & p.ok).to_numpy()
            elif t == "Into penalty box":
                m |= ((p.end_x >= 84.3) & p.end_y.between(20.4, 79.6) & ~((p.x >= 84.3) & p.y.between(20.4, 79.6)) & p.ok).to_numpy()
            elif t == "Long ball (≥ 30 m)":
                m |= (p.pass_len >= 30).to_numpy()
            elif t == "Switch of play":
                m |= ((dy >= 30) & (p.pass_len >= 30)).to_numpy()
            elif t == "Through the middle":
                m |= (p.end_y.between(36.5, 63.5) & p.y.between(36.5, 63.5) & (p.pass_dir == "Forward")).to_numpy()
            elif t == "Backward / recycling":
                m |= (p.pass_dir == "Backward").to_numpy()
        p = p[m]
    return p


def render(data):
    st.title("➡️ Pass Arrow Atlas")
    st.caption("Every pass as an arrow on the pitch. Filter by outcome, direction, length, xT, pass type or start region, colour it eight ways, then look at where passes are received and which zone-to-zone lanes carry the ball.")
    e, label, meta = scope(data, "pa")
    p0 = e[(e.event_type == "pass") & e.end_x.notna()]
    with st.container(border=True):
        a, b, c, d = st.columns([1.1, 1.8, 1.6, 1.3])
        outcome = a.radio("Outcome", ["All", "Completed", "Failed"], key="pa_out")
        dirs = b.multiselect("Direction", ["Forward", "Sideways", "Backward"], default=["Forward", "Sideways", "Backward"], key="pa_dir")
        length = c.slider("Length (m)", 0, 70, (0, 70), key="pa_len")
        xt_min = d.slider("Min xT added", 0.0, 0.15, 0.0, 0.01, key="pa_xt")
        a, b, c = st.columns([2, 1.6, 1.4])
        types = a.multiselect("Pass type (any of)", TYPES, key="pa_types")
        xr = b.slider("Start x (own goal → opp goal)", 0, 100, (0, 100), key="pa_x")
        yr = c.slider("Start y (right → left)", 0, 100, (0, 100), key="pa_y")
    p = _filter(p0, outcome, dirs, length, xt_min, types, (xr[0], xr[1], yr[0], yr[1]))
    ui.kpi_row([("Passes", f"{len(p):,}", f"of {len(p0):,} in scope", True), ("Completion", f"{p.ok.mean() * 100:.0f}%" if len(p) else "–", ""),
                ("Avg length", f"{p.pass_len.mean():.0f} m" if len(p) else "–", f"{(p.pass_dir == 'Forward').mean() * 100:.0f}% forward" if len(p) else ""),
                ("xT added", f"{p.xt.sum():.2f}", f"{p.xt.mean():+.3f} per completed pass" if len(p) else ""), ("Key passes / assists", f"{int(p.is_key_pass.sum())} / {int(p.is_assist.sum())}", "")])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["➡️ Arrows", "📥 Receiving map", "🛣️ Zone-to-zone lanes", "↔️ Origin vs destination"])
    with t1:
        c1, c2, c3, c4 = st.columns([1.5, 1.2, 1.2, 1.2])
        mode = c1.selectbox("Colour by", viz.PASS_COLOR_MODES, index=5, key="pa_mode")
        wmode = c2.selectbox("Arrow width", ["Constant", "xT added", "Pass length"], key="pa_wmode")
        maxn = c3.slider("Max arrows", 100, 1500, 600, 50, key="pa_max")
        heat = c4.checkbox("Origin heat underlay", False, key="pa_heat")
        fig = viz.pitch(height=620, title=f"{label} – {len(p):,} passes")
        if heat:
            viz.add_heat(fig, p.x, p.y, opacity=0.45)
        if wmode == "Constant":
            viz.add_pass_layer(fig, p, mode=mode, width=1.8, opacity=0.8, max_passes=maxn)
        else:
            q = p if len(p) <= maxn else p.sample(maxn, random_state=1)
            val = q.xt.fillna(0).clip(lower=0) if wmode == "xT added" else q.pass_len
            bands = pd.qcut(val.rank(method="first"), 3, labels=[1.0, 2.4, 4.2]) if len(q) >= 3 else pd.Series(2.0, index=q.index)
            for w in (1.0, 2.4, 4.2):
                sub = q[(bands.astype(float) == w) if len(q) >= 3 else q.index == q.index]
                if len(sub):
                    viz.add_pass_layer(fig, sub, mode=mode, width=w, opacity=0.8, max_passes=maxn)
        viz.attack_arrow(fig)
        ui.plot(fig, key="pa_arrows")
        st.caption("Hover an arrow for passer → receiver, distance, direction, xT. Click legend entries to isolate a colour group.")
    with t2:
        pr = p[p.ok]
        a, b = st.columns([2.4, 1])
        with a:
            fig = viz.pitch(height=580, title=f"Where passes are received – {len(pr):,} completed")
            viz.add_heat(fig, pr.end_x, pr.end_y, sigma=1.3)
            s = pr.sample(min(len(pr), 500), random_state=1)
            fig.add_trace(go.Scatter(x=viz.tx(s.end_x), y=viz.ty(s.end_y), mode="markers", showlegend=False, marker=dict(size=4, color="#fff", opacity=0.35),
                                     text=[f"{r.player_name} → {r.recipient if isinstance(r.recipient, str) else '?'} · {int(r.minute)}'" for r in s.itertuples()], hovertemplate="%{text}<extra></extra>"))
            viz.avg_marker(fig, pr.end_x, pr.end_y, text="avg reception")
            viz.attack_arrow(fig)
            ui.plot(fig, key="pa_recv")
        with b:
            rc = pr[pr.recipient.notna()].groupby("recipient").agg(Received=("ok", "size"), AvgX=("end_x", "mean"), xT=("xt", "sum")).sort_values("Received", ascending=False).head(12).round(1).reset_index()
            st.markdown("**Top receivers**")
            st.dataframe(rc.rename(columns={"recipient": "Player", "AvgX": "Avg x"}), hide_index=True, width="stretch")
    with t3:
        c1, c2, c3 = st.columns(3)
        grid = c1.selectbox("Grid", ["8 × 5", "6 × 4", "10 × 6"], key="pa_grid")
        topn = c2.slider("Lanes shown", 8, 60, 25, key="pa_top")
        metric = c3.radio("Width = ", ["Passes", "xT added"], horizontal=True, key="pa_lane_w")
        nx, ny = [int(v) for v in grid.split(" × ")]
        pc = p[p.ok].copy()
        pc["sx"] = np.clip((pc.x / 100 * nx).astype(int), 0, nx - 1); pc["sy"] = np.clip((pc.y / 100 * ny).astype(int), 0, ny - 1)
        pc["ex"] = np.clip((pc.end_x / 100 * nx).astype(int), 0, nx - 1); pc["ey"] = np.clip((pc.end_y / 100 * ny).astype(int), 0, ny - 1)
        g = pc[(pc.sx != pc.ex) | (pc.sy != pc.ey)].groupby(["sx", "sy", "ex", "ey"]).agg(n=("ok", "size"), xt=("xt", "sum")).reset_index()
        g["val"] = g.n if metric == "Passes" else g.xt.clip(lower=0)
        g = g.sort_values("val", ascending=False).head(topn)
        fig = viz.pitch(height=580, title="Busiest passing lanes between zones")
        cw, ch = viz.L / nx, viz.W / ny
        for i in range(nx + 1):
            fig.add_shape(type="line", x0=i * cw, x1=i * cw, y0=0, y1=viz.W, line=dict(color="rgba(255,255,255,0.12)", width=1), layer="above")
        for j in range(ny + 1):
            fig.add_shape(type="line", x0=0, x1=viz.L, y0=j * ch, y1=j * ch, line=dict(color="rgba(255,255,255,0.12)", width=1), layer="above")
        if len(g):
            vmax = g.val.max()
            pal = ["#64748b", viz.BLUE, viz.TEAM_A, viz.GOLD, viz.TEAM_B]
            qs = pd.qcut(g.val.rank(method="first"), 5, labels=False) if len(g) >= 5 else pd.Series(2, index=g.index)
            for k in range(5):
                sub = g[qs == k]
                if sub.empty:
                    continue
                x0 = (sub.sx + 0.5) * cw; y0 = (sub.sy + 0.5) * ch; x1 = (sub.ex + 0.5) * cw; y1 = (sub.ey + 0.5) * ch
                hov = [f"{int(r.n)} passes · xT {r.xt:+.2f}" for r in sub.itertuples()]
                viz._arrow_group(fig, x0.to_numpy(), y0.to_numpy(), x1.to_numpy(), y1.to_numpy(), pal[k], f"Lane tier {k + 1}", hov, width=1.5 + 7 * sub.val.max() / vmax, opacity=0.85)
        viz.attack_arrow(fig)
        a, b = st.columns([2.4, 1])
        with a:
            ui.plot(fig, key="pa_lanes")
        with b:
            t = g.assign(From=g.sx.astype(str) + "," + g.sy.astype(str), To=g.ex.astype(str) + "," + g.ey.astype(str))[["From", "To", "n", "xt"]].rename(columns={"n": "Passes", "xt": "xT"}).round(2)
            st.markdown("**Top lanes (zone x,y → zone x,y)**")
            st.dataframe(t, hide_index=True, width="stretch", height=480)
    with t4:
        a, b = st.columns(2)
        with a:
            fig = viz.pitch(height=430, title="Where passes START")
            viz.add_heat(fig, p.x, p.y)
            viz.attack_arrow(fig)
            ui.plot(fig, key="pa_o")
        with b:
            fig = viz.pitch(height=430, title="Where passes END (completed)")
            pe = p[p.ok]
            viz.add_heat(fig, pe.end_x, pe.end_y, colorscale=[[0, "rgba(167,139,250,0)"], [0.2, "rgba(167,139,250,0.2)"], [0.55, "rgba(244,114,182,0.6)"], [1, "rgba(251,191,36,0.95)"]])
            viz.attack_arrow(fig)
            ui.plot(fig, key="pa_d")
        gain = (pe.end_x - pe.x).mean() * 1.05 if len(pe) else 0
        ui.insight(f"On average a completed pass here moves the ball <b>{gain:+.1f} m</b> towards the opponent goal; {(pe.end_x >= 66.7).mean() * 100 if len(pe) else 0:.0f}% end in the final third.")
