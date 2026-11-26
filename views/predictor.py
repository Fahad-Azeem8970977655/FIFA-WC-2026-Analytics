"""Match Predictor: an if/else rule model and an ML model, run on pre-match stats and compared with the real results."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui, viz

CLASSES = ["H", "D", "A"]
NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
FEATS = ["elo_diff", "xg_diff", "xga_diff", "gf_diff", "ga_diff", "ppg_diff", "poss_diff", "shots_diff"]
FEAT_LABELS = {
    "elo_diff": "Elo difference", "xg_diff": "xG for / game (diff)", "xga_diff": "xG against / game (diff)", "gf_diff": "Goals for / game (diff)",
    "ga_diff": "Goals against / game (diff)", "ppg_diff": "Points / game (diff)", "poss_diff": "Possession % (diff)", "shots_diff": "Shots / game (diff)",
}
PRIOR = dict(gf=1.45, ga=1.45, xg=1.40, xga=1.40, poss=50.0, shots=12.0, ppg=1.2)
SHRINK = 2.0  # pseudo-games of prior, so one match does not dominate early on
MODELS = ["Logistic regression", "Random forest", "Gradient boosting"]


# --------------------------------------------------------------------------- #
# Pre-match features (only information available BEFORE kick-off)
# --------------------------------------------------------------------------- #
def _new_state():
    return dict(n=0, gf=0.0, ga=0.0, xg=0.0, xga=0.0, poss=0.0, shots=0.0, pts=0.0, elo=1500.0)


def _avg(s, k):
    return (s[k] + PRIOR[k] * SHRINK) / (s["n"] + SHRINK)


def _profile(s):
    return dict(elo=s["elo"], xg=_avg(s, "xg"), xga=_avg(s, "xga"), gf=_avg(s, "gf"), ga=_avg(s, "ga"),
                ppg=(s["pts"] + PRIOR["ppg"] * SHRINK) / (s["n"] + SHRINK), poss=_avg(s, "poss"), shots=_avg(s, "shots"), n=s["n"])


def _feat_row(sa, sb):
    a, b = _profile(sa), _profile(sb)
    return dict(elo_diff=a["elo"] - b["elo"], xg_diff=a["xg"] - b["xg"], xga_diff=a["xga"] - b["xga"], gf_diff=a["gf"] - b["gf"], ga_diff=a["ga"] - b["ga"],
                ppg_diff=a["ppg"] - b["ppg"], poss_diff=a["poss"] - b["poss"], shots_diff=a["shots"] - b["shots"], games=min(a["n"], b["n"]))


def _elo_update(sa, sb, ga, gb, k=60.0):
    we = 1 / (10 ** (-(sa["elo"] - sb["elo"]) / 400) + 1)
    gd = ga - gb
    w = 1.0 if gd > 0 else 0.0 if gd < 0 else 0.5
    n = abs(gd)
    g = 1 if n <= 1 else 1.5 if n == 2 else 1.75 + (n - 3) / 8
    d = k * g * (w - we)
    sa["elo"] += d
    sb["elo"] -= d


@st.cache_data(show_spinner=False)
def _build(_matches, _tm, key: str = "pred"):
    """One row per match in chronological order: pre-match feature differences + the real outcome."""
    m = _matches.sort_values("kickoff_utc").reset_index(drop=True)
    tmi = _tm.set_index(["match_key", "team"])
    state: dict[str, dict] = {}
    rows = []
    for i, x in enumerate(m.itertuples()):
        sh, sa = state.setdefault(x.home_team, _new_state()), state.setdefault(x.away_team, _new_state())
        f = _feat_row(sh, sa)
        res = "H" if x.home_goals > x.away_goals else "A" if x.home_goals < x.away_goals else "D"
        rows.append(dict(idx=i, match_key=x.match_key, stage=str(x.stage), is_knockout=bool(x.is_knockout), home=x.home_team, away=x.away_team,
                         score=f"{int(x.home_goals)}–{int(x.away_goals)}" + (f" ({int(x.home_pens)}–{int(x.away_pens)} p)" if x.went_to_penalties else ""),
                         actual=res, **f))
        # update with what really happened
        for t, o, gf, ga in ((x.home_team, x.away_team, x.home_goals, x.away_goals), (x.away_team, x.home_team, x.away_goals, x.home_goals)):
            s = state[t]
            try:
                r = tmi.loc[(x.match_key, t)]
                xg, xga = r.xg, tmi.loc[(x.match_key, o)].xg
                poss, shots = r.possession_pct, r.total_shots
            except KeyError:
                xg = xga = poss = shots = np.nan
            s["n"] += 1
            s["gf"] += gf
            s["ga"] += ga
            s["xg"] += xg if pd.notna(xg) else gf
            s["xga"] += xga if pd.notna(xga) else ga
            s["poss"] += poss if pd.notna(poss) else 50.0
            s["shots"] += shots if pd.notna(shots) else 12.0
            s["pts"] += 3 if gf > ga else 1 if gf == ga else 0
        _elo_update(state[x.home_team], state[x.away_team], x.home_goals, x.away_goals)
    return pd.DataFrame(rows), state


# --------------------------------------------------------------------------- #
# Model 1 – hand-written if / else rules
# --------------------------------------------------------------------------- #
def rule_predict(r, elo_gap: float, form_gap: float) -> str:
    form = (r.xg_diff - r.xga_diff)  # net xG per game, home minus away
    if r.elo_diff >= elo_gap and form >= -form_gap:
        return "H"
    elif r.elo_diff <= -elo_gap and form <= form_gap:
        return "A"
    elif abs(r.elo_diff) < elo_gap and abs(form) < form_gap:
        return "D"
    elif form > 0:
        return "H"
    else:
        return "A"


def rule_text(elo_gap: float, form_gap: float) -> str:
    return (
        "form = (home xG/game − home xGA/game) − (away xG/game − away xGA/game)\n\n"
        f"if   elo_diff >=  {elo_gap:g} and form >= -{form_gap:g}:           → HOME WIN\n"
        f"elif elo_diff <= -{elo_gap:g} and form <=  {form_gap:g}:           → AWAY WIN\n"
        f"elif |elo_diff| < {elo_gap:g} and |form| < {form_gap:g}:            → DRAW\n"
        "elif form > 0:                                          → HOME WIN\n"
        "else:                                                   → AWAY WIN"
    )


# --------------------------------------------------------------------------- #
# Model 2 – machine learning
# --------------------------------------------------------------------------- #
def _make_model(name: str):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=0, n_jobs=1)
    if name == "Gradient boosting":
        return GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.08, subsample=0.9, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))


def _proba(model, X) -> np.ndarray:
    p = model.predict_proba(X)
    cls = list(model.classes_)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(CLASSES):
        if c in cls:
            out[:, j] = p[:, cls.index(c)]
    return out


@st.cache_data(show_spinner=False)
def _run_ml(_df, model_name: str, mode: str, n_train: int, key: str):
    d = _df
    X, y = d[FEATS].to_numpy(), d.actual.to_numpy()
    P = np.full((len(d), 3), np.nan)
    if mode == "Fixed split":
        mdl = _make_model(model_name).fit(X[:n_train], y[:n_train])
        P[n_train:] = _proba(mdl, X[n_train:])
    else:  # walk-forward: before every test match, retrain on everything that already happened
        for i in range(n_train, len(d)):
            mdl = _make_model(model_name).fit(X[:i], y[:i])
            P[i] = _proba(mdl, X[i:i + 1])[0]
    return P


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def _acc(a, b) -> float:
    return float(np.mean(np.asarray(a) == np.asarray(b))) if len(a) else float("nan")


def _logloss(P, y) -> float:
    idx = np.array([CLASSES.index(v) for v in y])
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), idx], 1e-6, 1))))


def _brier(P, y) -> float:
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), [CLASSES.index(v) for v in y]] = 1
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def _confusion(actual, pred) -> np.ndarray:
    M = np.zeros((3, 3), dtype=int)
    for a, p in zip(actual, pred):
        M[CLASSES.index(a), CLASSES.index(p)] += 1
    return M


def _conf_fig(M: np.ndarray, title: str, height=330):
    lab = [NAMES[c] for c in CLASSES]
    fig = go.Figure(go.Heatmap(z=M, x=lab, y=lab, colorscale=[[0, "rgba(14,165,233,0.05)"], [1, "#0891b2"]], showscale=False,
                               text=M, texttemplate="%{text}", textfont=dict(size=15), hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} matches<extra></extra>"))
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return viz.style(fig, height=height, title=title, legend=False)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render(data):
    m, tm = data["matches"], data["tm"]
    st.title("🔮 Match Predictor – Rules vs Machine Learning")
    st.caption("Each match is predicted from statistics that were known **before kick-off only** (Elo, goals, xG, possession, shots and points per game of both teams, "
               "built match by match, no leakage). Press **Run** to predict, then see how the predictions compare with what really happened.")
    try:
        import sklearn  # noqa: F401
    except ImportError:
        st.error("The ML predictor needs scikit-learn: `pip install scikit-learn` (it is listed in requirements.txt).")
        return

    df, state = _build(m, tm)
    n = len(df)
    t_run, t_fix, t_how = st.tabs(["▶ Run predictor & compare with real results", "🎯 Predict any fixture", "ℹ️ How it works"])

    with t_fix:
        st.markdown("Pick any two teams. The models use each team's stats **at the end of the tournament** and are trained on all 104 matches.")
        teams = sorted(state)
        c1, c2, c3 = st.columns([1, 1, 1])
        ta = c1.selectbox("Team A", teams, index=teams.index("Spain") if "Spain" in teams else 0, key="pr_ta")
        tb = c2.selectbox("Team B", teams, index=teams.index("Argentina") if "Argentina" in teams else 1, key="pr_tb")
        mdl_f = c3.selectbox("ML model", MODELS, key="pr_model_f")
        if ta == tb:
            st.info("Choose two different teams.")
        else:
            row = _feat_row(state[ta], state[tb])
            X = pd.DataFrame([row])[FEATS].to_numpy()
            mdl = _make_model(mdl_f).fit(df[FEATS].to_numpy(), df.actual.to_numpy())
            p = _proba(mdl, X)[0]
            rr = pd.Series(row)
            rule = rule_predict(rr, st.session_state.get("pr_elo", 40), st.session_state.get("pr_form", 0.3))
            fig = go.Figure()
            for i, (c, col) in enumerate(zip(CLASSES, (viz.TEAM_A, "#94a3b8", viz.TEAM_B))):
                fig.add_trace(go.Bar(y=["ML probability"], x=[p[i] * 100], orientation="h", marker_color=col, text=f"{p[i]:.0%}", textposition="inside",
                                     name={"H": f"{ta} win", "D": "Draw", "A": f"{tb} win"}[c]))
            fig.update_layout(barmode="stack")
            fig.update_xaxes(title="Probability (%)", range=[0, 100])
            fig.update_yaxes(title=None)
            ui.plot(viz.style(fig, height=210, title=f"{ta} v {tb} – predicted outcome"), key="pr_fix")
            lab = {"H": f"{ta} win", "D": "Draw", "A": f"{tb} win"}
            ui.kpi_row([("Rule-based (if/else)", lab[rule], "uses the sliders on the Run tab", True), ("ML pick", lab[CLASSES[int(p.argmax())]], f"{p.max():.0%} confidence"),
                        ("Elo gap", f"{row['elo_diff']:+.0f}", f"{ta} minus {tb}"), ("Net xG/game gap", f"{row['xg_diff'] - row['xga_diff']:+.2f}", f"{ta} minus {tb}")])
            played = m[((m.home_team == ta) & (m.away_team == tb)) | ((m.home_team == tb) & (m.away_team == ta))]
            if len(played):
                st.markdown("**They really met:**")
                st.caption("This prediction uses end-of-tournament stats, which include that match, so it is not a blind test. Use the Run tab for the fair comparison.")
                for x in played.itertuples():
                    st.write(f"• {x.stage}: {x.home_team} {int(x.home_goals)}–{int(x.away_goals)} {x.away_team}" + (f" ({int(x.home_pens)}–{int(x.away_pens)} on penalties)" if x.went_to_penalties else ""))
            else:
                st.caption("These two teams did not meet at this tournament, so there is no real result to compare with.")

    with t_how:
        st.markdown(
            """
**Inputs (all known before kick-off).** For each team: Elo rating (same formula as *Power Rankings*), goals and xG for/against per game, points per game, possession % and shots per game,
each shrunk towards a league-average prior (two pseudo-games) so a single match does not dominate. The model sees the **difference** between home and away. The first matches of the tournament
therefore have little information – that is realistic.

**Rule-based (if/else).** A hand-written decision list: a clear Elo favourite with no worse form wins; similar Elo and similar form → draw; otherwise follow recent xG form. The two thresholds are yours to tune.

**ML.** Logistic regression, random forest or gradient boosting (scikit-learn) predict the probabilities of home win / draw / away win. *Fixed split* trains once on the first N matches;
*Walk-forward* retrains before every test match using only what has already been played.

**Comparison with reality.** Real results are the in-play scores in the dataset (penalty shoot-outs count as draws, the winner on penalties is not part of the 90/120-minute result).
Accuracy, a confusion matrix, log-loss and Brier score (for the probabilistic ML model) are computed on the test matches only.

**Caveats.** 104 matches is a tiny sample: one upset moves accuracy by about 3 points on 32 matches, and football draws are very hard to predict. Home/away labels are nominal at a neutral-venue tournament.
"""
        )

    with t_run:
        c1, c2, c3 = st.columns([1.1, 1, 1])
        with c1:
            model_name = st.selectbox("ML model", MODELS, key="pr_model")
            mode = st.radio("Training scheme", ["Fixed split", "Walk-forward"], horizontal=True, key="pr_mode",
                            help="Fixed split: train once on the first N matches, test on the rest. Walk-forward: before each test match, retrain on all matches already played.")
        with c2:
            n_train = st.slider("Train on the first … matches", 24, n - 8, 72, key="pr_ntrain", help="72 = the whole group stage; the knockouts are then the test set.")
            st.caption(f"Test set: the remaining **{n - n_train}** matches (those are predicted without peeking).")
        with c3:
            elo_gap = st.slider("Rule model: Elo gap that counts as a clear favourite", 10, 200, 40, 5, key="pr_elo")
            form_gap = st.slider("Rule model: net xG/game gap that counts as clear form", 0.05, 1.0, 0.3, 0.05, key="pr_form")
        st.code(rule_text(elo_gap, form_gap), language="python")

        sig = (model_name, mode, n_train, elo_gap, form_gap)
        if st.button("▶ Run predictor", type="primary", key="pr_run"):
            with st.spinner("Training and predicting…"):
                P = _run_ml(df, model_name, mode, n_train, "v1")
            st.session_state["pr_result"] = dict(sig=sig, P=P)
        res = st.session_state.get("pr_result")
        if res is None:
            st.info("Choose the settings above and press **▶ Run predictor**.")
            return
        if res["sig"] != sig:
            st.warning("Settings changed since the last run – press **▶ Run predictor** again to refresh the results below.")
        model_name, mode, n_train, elo_gap, form_gap = res["sig"]
        P = res["P"]

        test = df.iloc[n_train:].copy()
        Pt = P[n_train:]
        test["rule"] = [rule_predict(r, elo_gap, form_gap) for r in test.itertuples()]
        test["ml"] = [CLASSES[i] for i in Pt.argmax(1)]
        test["ml_conf"] = Pt.max(1)
        test["p_H"], test["p_D"], test["p_A"] = Pt[:, 0], Pt[:, 1], Pt[:, 2]
        test["elo_pick"] = np.where(test.elo_diff >= 0, "H", "A")
        test["always_home"] = "H"
        y = test.actual.to_numpy()

        acc = {"Rule-based (if/else)": _acc(test.rule, y), f"ML – {model_name}": _acc(test.ml, y),
               "Baseline: higher Elo wins": _acc(test.elo_pick, y), "Baseline: always home": _acc(test.always_home, y)}
        ll, br = _logloss(Pt, y), _brier(Pt, y)
        uniform = _logloss(np.full_like(Pt, 1 / 3), y)

        st.caption("Fair-play note: the rule thresholds were set to 40 Elo / 0.30 xG before looking at any result. Moving the sliders while watching the test accuracy tunes the rules on the answers, so treat big gains with suspicion.")
        st.markdown(f"### Results on {len(test)} matches that were predicted blind ({mode.lower()})")
        ui.kpi_row([
            ("Rule-based accuracy", f"{acc['Rule-based (if/else)']:.0%}", f"{int(round(acc['Rule-based (if/else)'] * len(test)))} of {len(test)} correct", True),
            ("ML accuracy", f"{acc[f'ML – {model_name}']:.0%}", f"{int(round(acc[f'ML – {model_name}'] * len(test)))} of {len(test)} correct"),
            ("Higher-Elo baseline", f"{acc['Baseline: higher Elo wins']:.0%}", "never predicts a draw"),
            ("ML log-loss", f"{ll:.3f}", f"random guess {uniform:.3f} (lower is better)"),
            ("ML Brier score", f"{br:.3f}", "lower is better"),
        ])
        st.write("")

        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=list(acc), y=[v * 100 for v in acc.values()], marker_color=[viz.GOLD if "Rule" in k else viz.TEAM_A if "ML" in k else "#64748b" for k in acc],
                                   text=[f"{v:.0%}" for v in acc.values()], textposition="outside"))
            fig.update_xaxes(title="Predictor")
            fig.update_yaxes(title="Correct predictions (%)", range=[0, 100])
            ui.plot(viz.style(fig, height=340, title="Accuracy vs the real results", legend=False), key="pr_acc")
        with b:
            fig = go.Figure()
            for lab, col, c in (("Rule-based (if/else)", "rule", viz.GOLD), (f"ML – {model_name}", "ml", viz.TEAM_A)):
                ok = (test[col] == test.actual).astype(int).cumsum() / np.arange(1, len(test) + 1) * 100
                fig.add_trace(go.Scatter(x=list(range(1, len(test) + 1)), y=ok, mode="lines", name=lab, line=dict(color=c, width=2.5)))
            fig.add_hline(y=100 / 3, line_dash="dash", line_color=viz.ref(), annotation_text="random guess", annotation_position="bottom right")
            fig.update_xaxes(title="Test matches played (chronological)")
            fig.update_yaxes(title="Running accuracy (%)", range=[0, 100])
            ui.plot(viz.style(fig, height=340, title="Running accuracy through the test matches"), key="pr_run_acc")

        a, b = st.columns(2)
        with a:
            ui.plot(_conf_fig(_confusion(y, test.rule), "Rule-based: predicted vs actual"), key="pr_cm1")
        with b:
            ui.plot(_conf_fig(_confusion(y, test.ml), f"ML ({model_name}): predicted vs actual"), key="pr_cm2")

        st.markdown("#### Accuracy by stage")
        bys = test.groupby("stage").apply(lambda g: pd.Series({"Matches": len(g), "Rule-based": _acc(g.rule, g.actual), "ML": _acc(g.ml, g.actual),
                                                               "Higher Elo": _acc(g.elo_pick, g.actual)}), include_groups=False).reset_index()
        shown = bys.copy()
        for c in ("Rule-based", "ML", "Higher Elo"):
            shown[c] = (shown[c] * 100).round(0).astype(int).astype(str) + "%"
        shown["Matches"] = shown["Matches"].astype(int)
        shown = shown.rename(columns={"stage": "Stage"})
        st.dataframe(shown, hide_index=True, width="stretch")

        st.markdown("#### Match-by-match: prediction vs real result")
        tbl = pd.DataFrame({
            "Match": test.match_key, "Stage": test.stage, "Fixture": test.home + " v " + test.away, "Real result": test.score + " · " + test.actual.map(NAMES),
            "Rule pick": test.rule.map(NAMES), "Rule": np.where(test.rule == test.actual, "✅", "❌"),
            "ML pick": test.ml.map(NAMES), "ML conf.": (test.ml_conf * 100).round(0).astype(int).astype(str) + "%", "ML": np.where(test.ml == test.actual, "✅", "❌"),
        })
        only = st.radio("Show", ["All", "Rule wrong", "ML wrong", "Both wrong", "Both right"], horizontal=True, key="pr_show")
        mask = {"All": np.ones(len(test), bool), "Rule wrong": test.rule != test.actual, "ML wrong": test.ml != test.actual,
                "Both wrong": (test.rule != test.actual) & (test.ml != test.actual), "Both right": (test.rule == test.actual) & (test.ml == test.actual)}[only]
        st.dataframe(tbl[np.asarray(mask)], hide_index=True, width="stretch", height=420)
        st.download_button("⬇️ Download predictions (CSV)", tbl.to_csv(index=False).encode("utf-8"), "wc2026_predictions_vs_real.csv", "text/csv", key="pr_dl")

        st.markdown("#### Look inside one prediction")
        lab = st.selectbox("Match", (test.match_key + " · " + test.home + " v " + test.away + " (" + test.score + ")").tolist(), key="pr_one")
        r = test[test.match_key == lab.split(" · ")[0]].iloc[0]
        fig = go.Figure()
        for c, col in zip(CLASSES, (viz.TEAM_A, "#94a3b8", viz.TEAM_B)):
            fig.add_trace(go.Bar(y=["ML probability"], x=[r[f"p_{c}"] * 100], orientation="h", name=NAMES[c].replace("Home", r.home).replace("Away", r.away),
                                 marker_color=col, text=f"{r[f'p_{c}']:.0%}", textposition="inside"))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="Probability (%)", range=[0, 100])
        fig.update_yaxes(title=None)
        ui.plot(viz.style(fig, height=210, title=f"{r.home} v {r.away} – real result: {r.score} ({NAMES[r.actual]})"), key="pr_prob")
        ui.insight(f"<b>Rule model:</b> {NAMES[r.rule]} {'✅' if r.rule == r.actual else '❌'} &nbsp;·&nbsp; <b>ML model:</b> {NAMES[r.ml]} ({r.ml_conf:.0%}) {'✅' if r.ml == r.actual else '❌'}"
                   f" &nbsp;·&nbsp; pre-match Elo gap {r.elo_diff:+.0f}, net xG/game gap {r.xg_diff - r.xga_diff:+.2f}.")
