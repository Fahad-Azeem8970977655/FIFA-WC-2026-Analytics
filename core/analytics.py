"""Advanced analytics built on the cached data tables (no Streamlit dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import skellam

L, W = 105.0, 68.0
STATES = ["Leading", "Level", "Trailing"]
REV = {"Leading": "Trailing", "Level": "Level", "Trailing": "Leading"}


# =========================================================================== #
# Game state
# =========================================================================== #
def _period_of(minute: float, added: float) -> int:
    if added and added > 0:
        return {45: 1, 90: 2, 105: 3, 120: 4}.get(int(minute), 2 if minute > 45 else 1)
    return 1 if minute <= 45 else 2 if minute <= 90 else 3 if minute <= 105 else 4


def goal_timeline(ev: pd.DataFrame, shots: pd.DataFrame) -> dict[str, list[tuple[float, str]]]:
    """match_key -> sorted [(time_key, scoring_team)]. time_key = period*1e5 + seconds. Uses exact event times when linked."""
    exact = ev[(ev.event_type == "shot") & ev.is_goal & ev.shot_fid.notna()].set_index(ev.loc[(ev.event_type == "shot") & ev.is_goal & ev.shot_fid.notna(), "shot_fid"].astype("int64"))
    out: dict[str, list] = {}
    g = shots[shots.is_goal & ~shots.is_shootout]
    for r in g.itertuples():
        if r.fotmob_shot_id in exact.index:
            e = exact.loc[r.fotmob_shot_id]
            if isinstance(e, pd.DataFrame):
                e = e.iloc[0]
            key = e.period_ord * 1e5 + e.t
        else:
            p = _period_of(r.minute, r.minute_added if pd.notna(r.minute_added) else 0)
            key = p * 1e5 + (r.minute_total - 0.5) * 60
        out.setdefault(r.match_key, []).append((float(key), r.scorer_team))
    return {k: sorted(v) for k, v in out.items()}


def add_game_state(ev: pd.DataFrame, shots: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tl = goal_timeline(ev, shots)
    ev = ev.copy()
    key = (ev.period_ord * 1e5 + ev.t).to_numpy()
    gs = np.zeros(len(ev), dtype=int)
    teams = ev.team.to_numpy()
    mks = ev.match_key.to_numpy()
    for mk, idx in ev.groupby("match_key").indices.items():
        goals = tl.get(mk, [])
        if not goals:
            continue
        gk = np.array([g[0] for g in goals])
        gt = np.array([g[1] for g in goals])
        for t in np.unique(teams[idx]):
            sel = idx[teams[idx] == t]
            own = np.sort(gk[gt == t])
            opp = np.sort(gk[gt != t])
            gs[sel] = np.searchsorted(own, key[sel], side="left") - np.searchsorted(opp, key[sel], side="left")
    ev["gs"] = gs
    ev["state"] = np.where(gs > 0, "Leading", np.where(gs < 0, "Trailing", "Level"))
    return ev, tl


def game_state_table(ev: pd.DataFrame, tl: dict) -> pd.DataFrame:
    """Per team-match-state sums: minutes, passes, opp passes, xG, shots, final-third passes, forward passes, defensive actions."""
    e = ev[ev.period_ord < 5]
    rows = []
    for mk, m in e.groupby("match_key"):
        teams = list(m.team.unique())
        if len(teams) != 2:
            continue
        goals = tl.get(mk, [])
        # minutes spent in each state (per period, continuous seconds)
        mins = {t: {s: 0.0 for s in STATES} for t in teams}
        for per, mp in m.groupby("period_ord"):
            a, b = per * 1e5 + mp.t.min(), per * 1e5 + mp.t.max()
            cuts = sorted({a, b, *[g[0] for g in goals if a < g[0] < b]})
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                for t in teams:
                    d = sum(1 for g in goals if g[0] < lo + 1e-6 and g[1] == t) - sum(1 for g in goals if g[0] < lo + 1e-6 and g[1] != t)
                    s = "Leading" if d > 0 else "Trailing" if d < 0 else "Level"
                    mins[t][s] += (hi - lo) / 60
        for t in teams:
            o = [x for x in teams if x != t][0]
            et, eo = m[m.team == t], m[m.team == o]
            for s in STATES:
                a, b = et[et.state == s], eo[eo.state == REV[s]]
                if mins[t][s] <= 0.01 and a.empty:
                    continue
                pa, pb = a[a.event_type == "pass"], b[b.event_type == "pass"]
                shots_ = a[a.event_type == "shot"]
                da = a[(a.event_type.isin(["tackle", "interception"]) | ((a.event_type == "foul") & ~a.ok)) & (a.x > 40)]
                rows.append(dict(match_key=mk, team=t, state=s, minutes=mins[t][s], passes=len(pa), opp_passes=len(pb), shots=len(shots_), xg=shots_.xg.sum(),
                                 goals=int(shots_.is_goal.sum()), ft_passes=int((pa.x >= 66.7).sum()), opp_ft_passes=int((pb.x >= 66.7).sum()),
                                 fwd=int((pa.pass_dir == "Forward").sum()), pass_len=pa.pass_len.sum(), def_actions=len(da), opp_own60=int((pb.x < 60).sum()),
                                 xt=pa.xt.sum(), progressive=int(pa.progressive.sum())))
    return pd.DataFrame(rows)


def summarise_state(gst: pd.DataFrame, by: str = "state") -> pd.DataFrame:
    g = gst.groupby(by).sum(numeric_only=True)
    out = pd.DataFrame(index=g.index)
    out["Minutes"] = g.minutes
    out["Possession %"] = g.passes / (g.passes + g.opp_passes) * 100
    out["Passes / min"] = g.passes / g.minutes
    out["xG / 90"] = g.xg / g.minutes * 90
    out["Shots / 90"] = g.shots / g.minutes * 90
    out["Field tilt %"] = g.ft_passes / (g.ft_passes + g.opp_ft_passes) * 100
    out["Forward pass %"] = g.fwd / g.passes * 100
    out["Avg pass length (m)"] = g.pass_len / g.passes
    out["PPDA"] = g.opp_own60 / g.def_actions.replace(0, np.nan)
    out["xT / 90"] = g.xt / g.minutes * 90
    return out.replace([np.inf, -np.inf], np.nan)


# =========================================================================== #
# Win probability
# =========================================================================== #
def win_probability(match_key: str, home: str, away: str, shots: pd.DataFrame, tm: pd.DataFrame, has_et: bool,
                    adjust: bool = True, prior_minutes: float = 30.0) -> pd.DataFrame:
    """Minute-by-minute P(home win / draw / away win) from the score, minute and xG-based scoring rates (Poisson / Skellam)."""
    avg = tm.xg.mean() / 90
    rate = {}
    for t in (home, away):
        o = tm[tm.team == t]
        opp = tm[tm.opponent == t]
        rate[t] = (o.xg.mean() / 90, opp.xg.mean() / 90)
    base_h = np.sqrt(rate[home][0] * rate[away][1]) if rate[home][0] > 0 and rate[away][1] > 0 else avg
    base_a = np.sqrt(rate[away][0] * rate[home][1]) if rate[away][0] > 0 and rate[home][1] > 0 else avg
    end = 120 if has_et else 90
    s = shots[(shots.match_key == match_key) & ~shots.is_shootout].copy()
    rows = []
    for m in range(0, end + 1):
        sm = s[s.minute_total <= m]
        gh = int(((sm.scorer_team == home) & sm.is_goal).sum())
        ga = int(((sm.scorer_team == away) & sm.is_goal).sum())
        xh, xa = sm[sm.team == home].xg.sum(), sm[sm.team == away].xg.sum()
        if adjust and m > 0:
            lh = (xh + prior_minutes * base_h) / (m + prior_minutes)
            la = (xa + prior_minutes * base_a) / (m + prior_minutes)
        else:
            lh, la = base_h, base_a
        rem = max(end - m, 0)
        d = gh - ga
        if rem == 0:
            ph, pd_, pa = float(d > 0), float(d == 0), float(d < 0)
        else:
            mu1, mu2 = lh * rem, la * rem
            pd_ = float(skellam.pmf(-d, mu1, mu2))
            ph = float(1 - skellam.cdf(-d, mu1, mu2))
            pa = float(skellam.cdf(-d - 1, mu1, mu2))
        rows.append(dict(minute=m, home=ph, draw=pd_, away=pa, gh=gh, ga=ga, xh=xh, xa=xa))
    return pd.DataFrame(rows)


# =========================================================================== #
# Shot-creating actions, xG chain / build-up
# =========================================================================== #
def build_sca(ev: pd.DataFrame) -> pd.DataFrame:
    seq = ev.seq_id.to_numpy()
    et = ev.event_type.to_numpy()
    ok = ev.ok.to_numpy()
    tt = ev.t.to_numpy()
    rows = []
    for i in np.where((et == "shot") & (seq >= 0))[0]:
        acts = []
        j = i - 1
        while j >= 0 and seq[j] == seq[i] and len(acts) < 2:
            if et[j] in ("pass", "dribble") and ok[j] and tt[i] - tt[j] <= 12:
                acts.append(j)
            j -= 1
        rec = dict(shot_idx=i, match_key=ev.match_key.iat[i], team=ev.team.iat[i], shooter=ev.player_name.iat[i], minute=ev.minute.iat[i], xg=ev.xg.iat[i],
                   is_goal=bool(ev.is_goal.iat[i]), sx=ev.x.iat[i], sy=ev.y.iat[i], seq_id=seq[i])
        for n, a in enumerate(acts, 1):
            rec.update({f"c{n}_player": ev.player_name.iat[a], f"c{n}_type": et[a], f"c{n}_x": ev.x.iat[a], f"c{n}_y": ev.y.iat[a],
                        f"c{n}_ex": ev.end_x.iat[a], f"c{n}_ey": ev.end_y.iat[a], f"c{n}_key": bool(ev.is_key_pass.iat[a]), f"c{n}_assist": bool(ev.is_assist.iat[a])})
        rows.append(rec)
    d = pd.DataFrame(rows)
    d["xg"] = d.xg.fillna(0.0)
    return d


def sca_player_table(sca: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    a = sca.rename(columns={"c1_player": "player"})[["player", "team", "xg", "is_goal"]].assign(kind="SCA1")
    b = sca[sca.c2_player.notna()].rename(columns={"c2_player": "player"})[["player", "team", "xg", "is_goal"]].assign(kind="SCA2")
    x = pd.concat([a, b])
    x = x[x.player.notna()]
    g = x.groupby(["player", "team"]).agg(SCA=("xg", "size"), GCA=("is_goal", "sum"), xG_created=("xg", "sum")).reset_index()
    g = g.merge(totals[["player_name", "national_team", "position_group", "minutes"]].rename(columns={"player_name": "player", "national_team": "team"}), on=["player", "team"], how="left")
    g["SCA /90"] = g.SCA / g.minutes.replace(0, np.nan) * 90
    return g


def xg_chain(ev: pd.DataFrame, sca: pd.DataFrame) -> pd.DataFrame:
    """xGChain (all involved players) and xGBuildup (excluding shooter and final passer)."""
    sq = sca[sca.xg > 0].set_index("seq_id")
    inv = ev[ev.seq_id.isin(sq.index) & ev.event_type.isin(["pass", "dribble", "shot"]) & ev.player_name.notna()][["seq_id", "player_name", "team"]].drop_duplicates()
    inv["xg"] = inv.seq_id.map(sq.xg)
    chain = inv.groupby(["player_name", "team"]).agg(xGChain=("xg", "sum"), Chains=("xg", "size")).reset_index()
    ex = sca.set_index("seq_id")[["shooter", "c1_player"]]
    inv = inv.join(ex, on="seq_id")
    bu = inv[(inv.player_name != inv.shooter) & (inv.player_name != inv.c1_player)].groupby(["player_name", "team"]).agg(xGBuildup=("xg", "sum")).reset_index()
    return chain.merge(bu, on=["player_name", "team"], how="left").fillna({"xGBuildup": 0})


def pass_motifs(ev: pd.DataFrame) -> pd.DataFrame:
    p = ev[(ev.event_type == "pass") & ev.ok & ev.recipient.notna() & (ev.seq_id >= 0)][["seq_id", "team", "player_name", "recipient"]].copy()
    p["np"] = p.groupby("seq_id").player_name.shift(-1)
    p["nr"] = p.groupby("seq_id").recipient.shift(-1)
    c = p[(p.np == p.recipient) & p.nr.notna()].rename(columns={"player_name": "A", "recipient": "B", "nr": "C"})[["team", "A", "B", "C"]]
    return c


def pagerank(pairs: pd.DataFrame, d: float = 0.85, iters: int = 60) -> pd.Series:
    nodes = sorted(set(pairs.A) | set(pairs.B))
    idx = {n: i for i, n in enumerate(nodes)}
    M = np.zeros((len(nodes), len(nodes)))
    for r in pairs.itertuples():
        M[idx[r.A], idx[r.B]] += r.n
    rs = M.sum(1, keepdims=True)
    P = np.divide(M, rs, out=np.full_like(M, 1 / len(nodes)), where=rs > 0)
    v = np.full(len(nodes), 1 / len(nodes))
    for _ in range(iters):
        v = (1 - d) / len(nodes) + d * v @ P
    return pd.Series(v, index=nodes)


# =========================================================================== #
# xG model
# =========================================================================== #
FEATURE_NAMES = ["Distance (m)", "Distance² /100", "Shot angle (rad)", "Header", "Corner routine", "Set-piece routine", "Throw-in routine", "Fast break", "Individual play", "Free kick"]


def shot_geometry(x_opta, y_opta):
    dx = (100 - np.asarray(x_opta, float)) * L / 100
    dy = (np.asarray(y_opta, float) - 50) * W / 100
    dist = np.hypot(dx, dy)
    ang = np.arctan2(7.32 * dx, dx ** 2 + dy ** 2 - (7.32 / 2) ** 2)
    ang = np.where(ang < 0, ang + np.pi, ang)
    return dist, ang


def design(df: pd.DataFrame) -> np.ndarray:
    dist, ang = shot_geometry(df.x_opta, df.y_opta)
    s = df.situation.to_numpy()
    X = np.c_[dist, dist ** 2 / 100, ang, (df.shotType == "Header").to_numpy().astype(float), s == "FromCorner", s == "SetPiece", s == "ThrowInSetPiece",
              s == "FastBreak", s == "IndividualPlay", s == "FreeKick"].astype(float)
    return X


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]

    def f(w):
        z = Z @ w
        ll = np.sum(np.logaddexp(0, z) - y * z)
        return ll + 0.5 * l2 * np.sum(w[1:] ** 2)

    def g(w):
        p = 1 / (1 + np.exp(-(Z @ w)))
        gr = Z.T @ (p - y)
        gr[1:] += l2 * w[1:]
        return gr

    w = minimize(f, np.zeros(Z.shape[1]), jac=g, method="L-BFGS-B").x
    return w, mu, sd


def predict(w, mu, sd, X):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)))


def auc(y, p):
    y = np.asarray(y)
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def model_shots(shots: pd.DataFrame) -> pd.DataFrame:
    return shots[(~shots.is_shootout) & (~shots.isowngoal) & (shots.situation != "Penalty") & shots.xg.notna()].copy()


def run_xg_model(shots: pd.DataFrame) -> dict:
    d = model_shots(shots).reset_index(drop=True)
    X, y = design(d), d.is_goal.to_numpy().astype(float)
    matches = sorted(d.match_key.unique())
    test_m = set(matches[::5])  # 20% hold-out by match
    te = d.match_key.isin(test_m).to_numpy()
    w, mu, sd = fit_logistic(X[~te], y[~te])
    p_all = predict(w, mu, sd, X)
    ll = lambda p: float(-np.mean(y[te] * np.log(np.clip(p[te], 1e-6, 1)) + (1 - y[te]) * np.log(np.clip(1 - p[te], 1e-6, 1))))
    prov = d.xg.to_numpy()
    d["xg_model"] = p_all
    return dict(df=d, w=w, mu=mu, sd=sd, test=te,
                metrics=pd.DataFrame({"Model": ["In-house logistic", "Provider (FotMob) xG"], "AUC": [auc(y[te], p_all[te]), auc(y[te], prov[te])],
                                      "Log-loss": [ll(p_all), ll(prov)], "Brier": [float(np.mean((p_all[te] - y[te]) ** 2)), float(np.mean((prov[te] - y[te]) ** 2))],
                                      "Total xG (hold-out)": [p_all[te].sum(), prov[te].sum()], "Goals (hold-out)": [y[te].sum()] * 2}))


# =========================================================================== #
# Fantasy
# =========================================================================== #
def fantasy_points(pm: pd.DataFrame, tm: pd.DataFrame, ev: pd.DataFrame, shots: pd.DataFrame, rules: dict) -> pd.DataFrame:
    d = pm[pm.minutes > 0][["match_key", "player_key", "player_name", "team", "position_group", "minutes", "goals", "assists", "saves", "is_starter"]].copy()
    ga = tm[["match_key", "team", "goals_against"]]
    d = d.merge(ga, on=["match_key", "team"], how="left")
    gp = d.position_group.map({"GK": rules["goal_gk"], "DEF": rules["goal_def"], "MID": rules["goal_mid"], "FWD": rules["goal_fwd"]})
    cs_pts = d.position_group.map({"GK": rules["cs_gk"], "DEF": rules["cs_def"], "MID": rules["cs_mid"], "FWD": 0})
    clean = (d.goals_against == 0) & (d.minutes >= 60)
    cards = ev[ev.event_type == "card"].groupby(["match_key", "player_name"]).size().rename("cards").reset_index()
    d = d.merge(cards, on=["match_key", "player_name"], how="left").fillna({"cards": 0})
    pen_miss = shots[(shots.situation == "Penalty") & ~shots.is_shootout & ~shots.is_goal].groupby(["match_key", "player_key"]).size().rename("pen_miss").reset_index()
    d = d.merge(pen_miss, on=["match_key", "player_key"], how="left").fillna({"pen_miss": 0})
    og = shots[shots.isowngoal & shots.is_goal].groupby(["match_key", "player_key"]).size().rename("own_goals").reset_index()
    d = d.merge(og, on=["match_key", "player_key"], how="left").fillna({"own_goals": 0})
    d["pts_app"] = np.where(d.minutes >= 60, rules["app60"], rules["app"])
    d["pts_goals"] = d.goals * gp
    d["pts_assists"] = d.assists * rules["assist"]
    d["pts_cs"] = np.where(clean, cs_pts, 0)
    d["pts_saves"] = np.where(d.position_group == "GK", (d.saves.fillna(0) // 3) * rules["save3"], 0)
    d["pts_cards"] = -d.cards * rules["card"]
    d["pts_pen"] = -d.pen_miss * rules["pen_miss"]
    d["pts_og"] = -d.own_goals * rules["own_goal"]
    pc = [c for c in d.columns if c.startswith("pts_")]
    d["points"] = d[pc].sum(axis=1)
    return d


def optimise_squad(players: pd.DataFrame, budget: float, formation: tuple[int, int, int], max_per_team: int = 3) -> pd.DataFrame:
    """Best XI by points under budget & formation (integer linear programme)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(players)
    c = -players.points.to_numpy()
    A, lo, hi = [], [], []
    pos = players.position_group.to_numpy()
    for grp, cnt in zip(["GK", "DEF", "MID", "FWD"], [1, *formation]):
        A.append((pos == grp).astype(float)); lo.append(cnt); hi.append(cnt)
    A.append(players.price.to_numpy()); lo.append(0); hi.append(budget)
    for t in players.team.unique():
        A.append((players.team.to_numpy() == t).astype(float)); lo.append(0); hi.append(max_per_team)
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(n), bounds=Bounds(0, 1))
    if not res.success:
        return players.iloc[0:0]
    return players[np.round(res.x) == 1]


# =========================================================================== #
# Result simulator (exact Poisson-binomial from every shot's xG)
# =========================================================================== #
def goal_distribution(xgs: np.ndarray, fixed: int = 0, maxg: int = 8) -> np.ndarray:
    d = np.array([1.0])
    for p in np.clip(np.asarray(xgs, float), 0, 1):
        d = np.convolve(d, [1 - p, p])
    if fixed:
        d = np.concatenate([np.zeros(fixed), d])
    out = np.zeros(maxg + 1)
    n = min(len(d), maxg + 1)
    out[:n] = d[:n]
    out[maxg] += d[maxg + 1:].sum() if len(d) > maxg + 1 else 0
    return out


def simulate_matches(shots: pd.DataFrame, matches: pd.DataFrame, maxg: int = 8) -> tuple[pd.DataFrame, dict]:
    s = shots[~shots.is_shootout]
    rows, mats = [], {}
    for r in matches.itertuples():
        m = s[s.match_key == r.match_key]
        og_h = int(((m.scorer_team == r.home_team) & m.isowngoal & m.is_goal).sum())
        og_a = int(((m.scorer_team == r.away_team) & m.isowngoal & m.is_goal).sum())
        xh = m[(m.team == r.home_team) & ~m.isowngoal].xg.fillna(0.05).to_numpy()
        xa = m[(m.team == r.away_team) & ~m.isowngoal].xg.fillna(0.05).to_numpy()
        dh, da = goal_distribution(xh, og_h, maxg), goal_distribution(xa, og_a, maxg)
        M = np.outer(dh, da)
        pw, pdw, pl = np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()
        # home index = row; tril(-1): home goals > away goals
        gh, ga = int(r.home_goals), int(r.away_goals)
        p_actual = M[min(gh, maxg), min(ga, maxg)]
        actual = "H" if gh > ga else "A" if ga > gh else "D"
        p_res = {"H": pw, "D": pdw, "A": pl}[actual]
        rows.append(dict(match_key=r.match_key, stage=str(r.stage), home=r.home_team, away=r.away_team, gh=gh, ga=ga, xg_h=xh.sum() + og_h, xg_a=xa.sum() + og_a,
                         p_home=pw, p_draw=pdw, p_away=pl, actual=actual, p_actual_result=p_res, p_actual_score=p_actual,
                         xpts_h=3 * pw + pdw, xpts_a=3 * pl + pdw, pts_h=3 if actual == "H" else 1 if actual == "D" else 0, pts_a=3 if actual == "A" else 1 if actual == "D" else 0,
                         deserved="H" if pw >= max(pdw, pl) else "A" if pl >= max(pw, pdw) else "D"))
        mats[r.match_key] = M
    return pd.DataFrame(rows), mats


# =========================================================================== #
# Match excitement
# =========================================================================== #
def excitement_table(shots: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    s = shots[~shots.is_shootout]
    rows = []
    for r in matches.itertuples():
        m = s[s.match_key == r.match_key]
        g = m[m.is_goal].sort_values("minute_total")
        diff, leader, changes, worst = 0, 0, 0, 0
        deficit_winner = 0
        winner = r.winner
        for x in g.itertuples():
            diff += 1 if x.scorer_team == r.home_team else -1
            new = int(np.sign(diff))
            if new != leader and (leader != 0 or new != 0):
                changes += 1
            leader = new
            if winner == r.home_team:
                deficit_winner = max(deficit_winner, -diff)
            elif winner == r.away_team:
                deficit_winner = max(deficit_winner, diff)
        late = int((g.minute_total >= 75).sum())
        xh, xa = m[m.team == r.home_team].xg.sum(), m[m.team == r.away_team].xg.sum()
        rows.append(dict(match_key=r.match_key, stage=str(r.stage), home=r.home_team, away=r.away_team, score=f"{int(r.home_goals)}–{int(r.away_goals)}", goals=len(g),
                         xg=xh + xa, shots=len(m), big_chances=int((m.xg >= 0.3).sum()), lead_changes=changes, late_goals=late, comeback=deficit_winner,
                         closeness=1 - abs(xh - xa) / max(xh + xa, 0.1), extra=int(bool(r.went_to_penalties) or r.total_goals >= 0 and False)))
    d = pd.DataFrame(rows)
    d["extra"] = d.match_key.map(matches.set_index("match_key").went_to_penalties.astype(int))
    mx = lambda c: d[c].max() if d[c].max() > 0 else 1
    d["score_total"] = 100 * (0.25 * d.goals / mx("goals") + 0.15 * d.xg / mx("xg") + 0.10 * d.shots / mx("shots") + 0.10 * d.big_chances / mx("big_chances")
                              + 0.15 * d.lead_changes / mx("lead_changes") + 0.10 * d.late_goals / mx("late_goals") + 0.10 * d.closeness + 0.05 * d.extra)
    return d


# =========================================================================== #
# Substitution impact
# =========================================================================== #
def substitution_windows(ev: pd.DataFrame, pm: pd.DataFrame, win: int = 15) -> pd.DataFrame:
    e = ev[ev.period_ord < 5]
    first = e.groupby(["match_key", "team", "player_key"]).minute.min().rename("on_min").reset_index()
    bench = pm[(~pm.is_starter) & (pm.minutes > 0)][["match_key", "team", "player_key", "player_name", "position_group"]]
    b = bench.merge(first, on=["match_key", "team", "player_key"], how="left")
    b = b[b.on_min.notna() & (b.on_min >= 30)]
    ends = e.groupby("match_key").minute.max()
    by_match = {k: v for k, v in e.groupby("match_key")}
    rows = []
    for (mk, team, m0), g in b.groupby(["match_key", "team", "on_min"]):
        em = by_match[mk]
        end = float(ends[mk]) + 1
        lo, hi = max(0.0, m0 - win), min(end, m0 + win)
        if m0 - lo < 8 or hi - m0 < 8:
            continue
        opp = em[em.team != team]
        mine = em[em.team == team]

        def met(a, c):
            t, o = mine[(mine.minute >= a) & (mine.minute < c)], opp[(opp.minute >= a) & (opp.minute < c)]
            pt, po = t[t.event_type == "pass"], o[o.event_type == "pass"]
            ft, fo = (pt.x >= 66.7).sum(), (po.x >= 66.7).sum()
            n = c - a
            return dict(xgf=t[t.event_type == "shot"].xg.sum() / n * win, xga=o[o.event_type == "shot"].xg.sum() / n * win,
                        poss=len(pt) / max(len(pt) + len(po), 1) * 100, tilt=ft / max(ft + fo, 1) * 100, xt=pt.xt.sum() / n * win)
        b_, a_ = met(lo, m0), met(m0, hi)
        st_ = mine[(mine.minute >= m0 - 2) & (mine.minute <= m0 + 1)].state
        state = st_.mode().iloc[0] if len(st_) else "Level"
        rows.append(dict(match_key=mk, team=team, minute=float(m0), n_subs=len(g), players=", ".join(g.player_name), positions=", ".join(sorted(set(g.position_group))), state=state,
                         **{f"{k}_b": v for k, v in b_.items()}, **{f"{k}_a": v for k, v in a_.items()}))
    d = pd.DataFrame(rows)
    d["xgd_change"] = (d.xgf_a - d.xga_a) - (d.xgf_b - d.xga_b)
    d["xgf_change"], d["xga_change"] = d.xgf_a - d.xgf_b, d.xga_a - d.xga_b
    d["poss_change"], d["tilt_change"], d["xt_change"] = d.poss_a - d.poss_b, d.tilt_a - d.tilt_b, d.xt_a - d.xt_b
    return d


# =========================================================================== #
# Counter-press (ball regained within N seconds of losing it)
# =========================================================================== #
def counterpress_table(ev: pd.DataFrame, within: float = 5.0, shot_within: float = 10.0) -> pd.DataFrame:
    e = ev[ev.period_ord < 5].copy()
    e["tk"] = e.period_ord * 1e5 + e.t
    loss = e[((e.event_type == "pass") & ~e.ok) | (e.event_type.isin(["dribble", "touch"]) & ~e.ok)][["match_key", "team", "tk", "x", "y", "player_name", "minute", "event_type", "state"]].copy()
    loss = loss.sort_values("tk")
    win = e[e.event_type.isin(["tackle", "interception", "recovery"]) & e.ok][["match_key", "team", "tk", "x", "y", "player_name", "event_type"]].rename(
        columns={"tk": "win_tk", "x": "win_x", "y": "win_y", "player_name": "win_player", "event_type": "win_type"})
    win["tk"] = win.win_tk
    win = win.sort_values("tk")
    out = pd.merge_asof(loss, win, on="tk", by=["match_key", "team"], direction="forward", tolerance=within)
    sh = e[e.event_type == "shot"][["match_key", "team", "tk", "xg", "is_goal"]].rename(columns={"xg": "shot_xg", "is_goal": "shot_goal"})
    sh["tk"] = sh.tk
    out = pd.merge_asof(out.sort_values("tk"), sh.sort_values("tk"), on="tk", by=["match_key", "team"], direction="forward", tolerance=shot_within)
    out["regained"] = out.win_tk.notna()
    out["gap"] = out.win_tk - out.tk
    out["shot_xg"] = out.shot_xg.fillna(0)
    out["led_to_shot"] = out.shot_xg > 0
    out["shot_goal"] = out.shot_goal.fillna(False).astype(bool)
    return out.reset_index(drop=True)
