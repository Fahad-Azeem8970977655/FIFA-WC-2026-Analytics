"""Data Explorer: browse, filter, chart and export any table used by the dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import ui, viz

DATASETS = {
    "Matches": "matches", "Players (profile)": "players", "Player totals": "totals", "Player × match": "pm", "Team × match": "tm",
    "Shots (xG)": "shots", "Goals (with build-up)": "goals", "Events (160 k rows)": "ev", "Possession sequences": "seqs",
    "Corners": "corners", "Transitions (ball win → move)": "trans", "Team tactics per match": "tact",
}


def render(data):
    st.title("🗃️ Data Explorer")
    st.caption("Browse every table the dashboard is built on, filter it, plot it and download what you need.")
    c1, c2 = st.columns([1.4, 3])
    name = c1.selectbox("Dataset", list(DATASETS), key="de_ds")
    df = data[DATASETS[name]]
    df = df.copy()
    c2.markdown(f"**{len(df):,} rows × {df.shape[1]} columns**")
    with st.container(border=True):
        a, b, c = st.columns([2, 1.4, 2.2])
        cols = a.multiselect("Columns", list(df.columns), default=list(df.columns)[:14], key=f"de_cols_{name}")
        text_cols = [x for x in df.columns if df[x].dtype == object or str(df[x].dtype).startswith(("str", "category"))]
        q = b.text_input("Search text", key=f"de_q_{name}")
        num_cols = [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x]) and df[x].dtype != bool]
        nf = c.selectbox("Numeric filter", ["(none)"] + num_cols, key=f"de_nf_{name}")
    if q and text_cols:
        mask = np.zeros(len(df), dtype=bool)
        for col in text_cols:
            mask |= df[col].astype(str).str.contains(q, case=False, na=False).to_numpy()
        df = df[mask]
    if nf != "(none)":
        lo, hi = float(df[nf].min()), float(df[nf].max())
        if lo < hi:
            rng = st.slider(nf, lo, hi, (lo, hi), key=f"de_rng_{name}")
            df = df[df[nf].between(*rng)]
    show = df[cols] if cols else df
    st.dataframe(show.head(2000), hide_index=True, width="stretch", height=420)
    st.caption(f"Showing up to 2,000 of {len(df):,} filtered rows.")
    st.download_button("⬇️ Download filtered data (CSV)", show.to_csv(index=False).encode(), f"wc2026_{DATASETS[name]}.csv", "text/csv")

    st.markdown("### Quick chart builder")
    if len(num_cols) >= 1 and len(df) > 0:
        a, b, c, d = st.columns(4)
        kind = a.selectbox("Chart", ["Scatter", "Bar (mean)", "Histogram", "Box"], key=f"de_kind_{name}")
        x = b.selectbox("X", list(df.columns), index=list(df.columns).index(num_cols[0]) if num_cols[0] in df.columns else 0, key=f"de_x_{name}")
        y = c.selectbox("Y", ["(count)"] + num_cols, index=min(2, len(num_cols)), key=f"de_y_{name}")
        col = d.selectbox("Colour", ["(none)"] + list(df.columns), key=f"de_c_{name}")
        d2 = df.sample(min(len(df), 5000), random_state=1)
        colr = None if col == "(none)" or d2[col].nunique() > 30 else col
        try:
            if kind == "Scatter" and y != "(count)":
                fig = px.scatter(d2, x=x, y=y, color=colr)
            elif kind == "Histogram":
                fig = px.histogram(d2, x=x, color=colr)
            elif kind == "Box" and y != "(count)":
                fig = px.box(d2, x=x if d2[x].nunique() < 30 else None, y=y, color=colr)
            else:
                g = d2.groupby(x)[y].mean().reset_index() if y != "(count)" else d2.groupby(x).size().reset_index(name="count")
                fig = px.bar(g.sort_values(g.columns[1], ascending=False).head(40), x=x, y=g.columns[1])
            ui.plot(viz.style(fig, height=430, title=f"{kind}: {y} by {x}"), key=f"de_fig_{name}")
        except Exception as e:  # noqa: BLE001
            st.info(f"This combination can't be plotted ({e}). Try different columns.")
