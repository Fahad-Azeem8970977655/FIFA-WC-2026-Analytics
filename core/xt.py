"""Expected Threat (xT) model and team tactical metrics (PPDA, field tilt, line height, ...)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NX, NY = 16, 12


def _cell(x, y):
    ix = np.clip((np.asarray(x, float) / 100 * NX).astype(int), 0, NX - 1)
    iy = np.clip((np.asarray(y, float) / 100 * NY).astype(int), 0, NY - 1)
    return ix, iy


def compute_xt_grid(ev: pd.DataFrame, shots: pd.DataFrame, iterations: int = 40) -> np.ndarray:
    """Data-driven xT (Singh 2018): xT(c) = s*g + m*sum_c' T(c->c') xT(c'), solved iteratively.

    Built from this tournament's passes (moves) and shots (xG as shot value). Returns grid [NY, NX].
    """
    p = ev[(ev.event_type == "pass") & ev.end_x.notna()]
    sx, sy = _cell(p.x, p.y)
    ex, ey = _cell(p.end_x, p.end_y)
    moves = np.zeros((NY, NX))
    np.add.at(moves, (sy, sx), 1)

    ok = p.ok.to_numpy()
    start = sy * NX + sx
    end = ey * NX + ex
    T = np.zeros((NY * NX, NY * NX))
    np.add.at(T, (start[ok], end[ok]), 1)
    T = T / np.maximum(moves.reshape(-1, 1), 1)  # failed passes keep probability mass out (turnover)

    s = shots[(~shots.is_shootout) & (~shots.isowngoal) & (shots.situation != "Penalty")]
    hx, hy = _cell(s.x_opta, s.y_opta)
    n_shots = np.zeros((NY, NX))
    xg_sum = np.zeros((NY, NX))
    np.add.at(n_shots, (hy, hx), 1)
    np.add.at(xg_sum, (hy, hx), s.xg.fillna(0).to_numpy())
    g = (xg_sum + 0.08 * 4) / (n_shots + 4)

    tot = moves + n_shots
    sp = np.where(tot > 0, n_shots / np.maximum(tot, 1), 0)
    mp = 1 - sp
    xt = np.zeros(NY * NX)
    base = (sp * g).reshape(-1)
    for _ in range(iterations):
        xt = base + mp.reshape(-1) * (T @ xt)
    return xt.reshape(NY, NX)


def add_pass_xt(ev: pd.DataFrame, grid: np.ndarray) -> pd.Series:
    """xT added by each completed pass (end value - start value)."""
    m = (ev.event_type == "pass") & ev.ok & ev.end_x.notna()
    out = pd.Series(np.nan, index=ev.index)
    sx, sy = _cell(ev.loc[m, "x"], ev.loc[m, "y"])
    ex, ey = _cell(ev.loc[m, "end_x"], ev.loc[m, "end_y"])
    out.loc[m] = grid[ey, ex] - grid[sy, sx]
    return out


def tactics_table(ev: pd.DataFrame, seqs: pd.DataFrame) -> pd.DataFrame:
    """Per team-match tactical indicators (in-play only)."""
    ev = ev[ev.period_ord < 5]
    rows = []
    seq_avg = seqs[seqs.n_passes > 0].groupby(["match_key", "team"]).n_passes.mean()
    for mk, e in ev.groupby("match_key"):
        teams = list(e.team.unique())
        for t in teams:
            others = [x for x in teams if x != t]
            if not others:
                continue
            o = others[0]
            et, eo = e[e.team == t], e[e.team == o]
            pt, po = et[et.event_type == "pass"], eo[eo.event_type == "pass"]
            ft_t, ft_o = (pt.x >= 66.7).sum(), (po.x >= 66.7).sum()
            def_act = et[(et.event_type.isin(["tackle", "interception"]) | ((et.event_type == "foul") & ~et.ok)) & (et.x > 40)]
            ppda = (po.x < 60).sum() / max(len(def_act), 1)
            line = et[et.event_type.isin(["tackle", "interception", "clearance"])].x.median()
            win = et[(et.event_type.isin(["tackle", "interception", "recovery"])) & et.ok]
            high_to = int((win.x >= 66.7).sum())
            long_balls = (pt.pass_len >= 30).mean() if len(pt) else np.nan
            rows.append(dict(
                match_key=mk, team=t, opponent=o, passes=len(pt),
                field_tilt=ft_t / max(ft_t + ft_o, 1) * 100,
                ppda=ppda, def_line=line, high_turnovers=high_to,
                xt=pt.xt.sum(), fwd_share=(pt.pass_dir == "Forward").mean() * 100 if len(pt) else np.nan,
                avg_pass_len=pt.pass_len.mean(), long_ball_share=long_balls * 100,
                prog_passes=int(pt.progressive.sum()),
                box_entries=int(((pt.end_x >= 84.3) & (pt.end_y.between(20.4, 79.6)) & ~((pt.x >= 84.3) & pt.y.between(20.4, 79.6)) & pt.ok).sum()),
                seq_passes=seq_avg.get((mk, t), np.nan),
            ))
    return pd.DataFrame(rows)
