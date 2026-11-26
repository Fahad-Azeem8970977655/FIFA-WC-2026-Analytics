"""xG Model Lab: build an in-house xG model from shot geometry and compare it with the provider's xG."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz
from core.analytics import FEATURE_NAMES, design, predict, run_xg_model, shot_geometry


@st.cache_resource(show_spinner="Fitting xG model…")
def _model(_shots, key="xgm"):
    return run_xg_model(_shots)


def _prob(res, x, y, header=False, situation="RegularPlay"):
    d = pd.DataFrame({"x_opta": np.atleast_1d(x), "y_opta": np.atleast_1d(y)})
    d["shotType"] = "Header" if header else "RightFoot"
    d["situation"] = situation
    return predict(res["w"], res["mu"], res["sd"], design(d))


def render(data):
    shots = data["shots"]
    res = _model(shots)
    d = res["df"]
    st.title("🧮 xG Model Lab")
    st.caption("A transparent logistic-regression xG model built only from shot location (distance, angle), body part and situation – "
               "fitted on 80% of matches and evaluated on the 20% held-out matches – benchmarked against the provider's richer xG.")
    ui.kpi_row([
        ("Shots modelled", f"{len(d):,}", "open play & set pieces (no penalties)", True),
        ("Hold-out AUC", f"{res['metrics'].AUC.iloc[0]:.3f}", f"provider {res['metrics'].AUC.iloc[1]:.3f}"),
        ("Hold-out Brier", f"{res['metrics'].Brier.iloc[0]:.4f}", f"provider {res['metrics'].Brier.iloc[1]:.4f}"),
        ("Total xG (all shots)", f"{d.xg_model.sum():.0f} vs {d.xg.sum():.0f}", f"{int(d.is_goal.sum())} actual goals"),
    ])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["📐 Model & accuracy", "🗺️ xG surface & calculator", "🔍 Model vs provider", "🎯 Finishing"])
    with t1:
        a, b = st.columns([1, 1.2])
        with a:
            st.dataframe(res["metrics"].round(4), hide_index=True, width="stretch")
            coef = pd.DataFrame({"Feature": FEATURE_NAMES, "Coefficient (standardised)": res["w"][1:]}).sort_values("Coefficient (standardised)")
            fig = go.Figure(go.Bar(y=coef.Feature, x=coef["Coefficient (standardised)"], orientation="h", marker_color=[viz.GREEN if v > 0 else viz.RED for v in coef["Coefficient (standardised)"]]))
            ui.plot(viz.style(fig, height=380, title="What drives a goal (log-odds)", legend=False), key="xl_coef")
        with b:
            te = d[res["test"]]
            te = te.assign(bin=pd.qcut(te.xg_model, 8, duplicates="drop"))
            cal = te.groupby("bin", observed=True).agg(pred=("xg_model", "mean"), prov=("xg", "mean"), act=("is_goal", "mean"), n=("is_goal", "size")).reset_index()
            fig = go.Figure()
            fig.add_scatter(x=[0, 0.6], y=[0, 0.6], mode="lines", line=dict(color=viz.ref(), dash="dash"), name="Perfect")
            fig.add_scatter(x=cal.pred, y=cal.act, mode="lines+markers", name="In-house model", line=dict(color=viz.TEAM_A, width=3))
            fig.add_scatter(x=cal.prov, y=cal.act, mode="lines+markers", name="Provider xG", line=dict(color=viz.GOLD, width=3))
            fig.update_xaxes(title="Predicted goal probability"); fig.update_yaxes(title="Observed goal rate")
            ui.plot(viz.style(fig, height=470, title="Calibration on hold-out matches (8 quantile bins)"), key="xl_cal")
    with t2:
        c1, c2, c3 = st.columns(3)
        header = c1.checkbox("Header", False, key="xl_head")
        sit = c2.selectbox("Situation", ["RegularPlay", "FromCorner", "FastBreak", "SetPiece", "IndividualPlay", "FreeKick"], key="xl_sit")
        which = c3.radio("Surface", ["In-house model", "Provider mean xG"], horizontal=True, key="xl_which")
        gx, gy = np.meshgrid(np.linspace(55, 100, 46), np.linspace(2, 98, 49))
        if which == "In-house model":
            z = _prob(res, gx.ravel(), gy.ravel(), header, sit).reshape(gx.shape)
        else:
            sub = d[(d.situation == sit) & ((d.shotType == "Header") == header)] if len(d[(d.situation == sit) & ((d.shotType == "Header") == header)]) > 30 else d
            H, xe, ye = np.histogram2d(sub.x_opta, sub.y_opta, bins=[46, 49], range=[[55, 100], [2, 98]], weights=sub.xg)
            C, _, _ = np.histogram2d(sub.x_opta, sub.y_opta, bins=[46, 49], range=[[55, 100], [2, 98]])
            from scipy.ndimage import gaussian_filter
            z = (gaussian_filter(H, 1.2) / np.maximum(gaussian_filter(C, 1.2), 1e-6)).T
            gx, gy = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
        a, b = st.columns([2.2, 1])
        with a:
            fig = viz.pitch(height=560, half=True, title=f"xG of a shot from every location – {which.lower()}")
            fig.add_trace(go.Heatmap(x=viz.tx(gx[0]), y=viz.ty(gy[:, 0]), z=z, zsmooth="best", colorscale=[[0, "rgba(15,59,42,0)"], [0.15, "rgba(34,211,238,0.3)"], [0.5, "rgba(250,204,21,0.65)"], [1, "rgba(239,68,68,0.95)"]],
                                     colorbar=dict(title="xG", thickness=10, len=0.6), hovertemplate="xG %{z:.2f}<extra></extra>", zmin=0, zmax=0.6))
            viz.attack_arrow(fig)
            ui.plot(fig, key="xl_surface")
        with b:
            st.markdown("**xG calculator**")
            px_ = st.slider("Distance from goal line (x, % of pitch)", 55, 100, 88, key="xl_x")
            py_ = st.slider("Lateral position (y, % – 50 = centre)", 0, 100, 50, key="xl_y")
            p = float(_prob(res, px_, py_, header, sit)[0])
            dist, ang = shot_geometry(px_, py_)
            ui.kpi("Model xG", f"{p:.3f}", f"{float(dist):.1f} m · angle {np.degrees(float(ang)):.0f}°", True)
            st.write("")
            fig = viz.pitch(height=300, half=True)
            fig.add_trace(go.Scatter(x=[viz.tx(px_), viz.tx(100)], y=[viz.ty(py_), viz.ty(100 - 0)], mode="lines", line=dict(color=viz.GOLD, dash="dot"), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[viz.tx(px_)], y=[viz.ty(py_)], mode="markers", marker=dict(size=16, color=viz.GOLD, symbol="star"), showlegend=False, hoverinfo="skip"))
            ui.plot(fig, key="xl_calc")
    with t3:
        d = d.assign(diff=d.xg - d.xg_model)
        a, b = st.columns(2)
        with a:
            fig = px.scatter(d.sample(min(len(d), 1800), random_state=1), x="xg_model", y="xg", color="is_goal", hover_name="player_name", opacity=0.6, color_discrete_map={True: viz.GOLD, False: "#64748b"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=viz.ref(), dash="dash"))
            fig.update_xaxes(title="In-house xG"); fig.update_yaxes(title="Provider xG")
            ui.plot(viz.style(fig, height=420, title="Per-shot agreement"), key="xl_sc")
        with b:
            fig = viz.pitch(height=420, half=True, title="Where the provider rates shots HIGHER than geometry alone")
            viz.add_heat(fig, d[d["diff"] > 0.05].x_opta, d[d["diff"] > 0.05].y_opta, sigma=1.3, opacity=0.8)
            viz.attack_arrow(fig)
            ui.plot(fig, key="xl_diffmap")
        st.markdown("**Largest disagreements** – shots whose context (defender pressure, assist type, big chance) pushed the provider far from the geometry-only model")
        top = d.reindex(d["diff"].abs().sort_values(ascending=False).index).head(12)[["match_key", "player_name", "team", "minute", "situation", "shotType", "xg", "xg_model", "is_goal"]]
        top.columns = ["Match", "Player", "Team", "Min", "Situation", "Body part", "Provider xG", "Model xG", "Goal"]
        st.dataframe(top.round(3), hide_index=True, width="stretch")
    with t4:
        p = d.groupby(["player_name", "team"]).agg(Shots=("xg", "size"), Goals=("is_goal", "sum"), Provider=("xg", "sum"), Model=("xg_model", "sum")).reset_index()
        p = p[p.Shots >= 8]
        p["Goals − provider xG"] = p.Goals - p.Provider
        p["Goals − model xG"] = p.Goals - p.Model
        a, b = st.columns(2)
        with a:
            fig = px.scatter(p, x="Provider", y="Goals", text="player_name", size="Shots", color="Goals − provider xG", color_continuous_scale=["#f87171", "#334155", "#22d3a6"], color_continuous_midpoint=0)
            m_ = max(p.Provider.max(), p.Goals.max()) + 1
            fig.add_shape(type="line", x0=0, y0=0, x1=m_, y1=m_, line=dict(color=viz.ref(), dash="dash"))
            fig.update_traces(textposition="top center", textfont_size=9)
            ui.plot(viz.style(fig, height=480, title="Finishers vs provider xG (≥ 8 shots)", legend=False), key="xl_fin")
        with b:
            st.markdown("**Best finishers** (goals above provider xG)")
            st.dataframe(p.sort_values("Goals − provider xG", ascending=False).head(10)[["player_name", "team", "Shots", "Goals", "Provider", "Model", "Goals − provider xG"]].round(2).rename(columns={"player_name": "Player", "team": "Team"}), hide_index=True, width="stretch")
            st.markdown("**Most wasteful** (below xG)")
            st.dataframe(p.sort_values("Goals − provider xG").head(10)[["player_name", "team", "Shots", "Goals", "Provider", "Model", "Goals − provider xG"]].round(2).rename(columns={"player_name": "Player", "team": "Team"}), hide_index=True, width="stretch")
