"""Data layer for the World Cup 2026 dashboard.

Everything heavy (CSV loading, possession-sequence detection, shot<->event linking,
goal build-up extraction) is done once and cached with ``st.cache_resource``.
The returned DataFrames are shared – never mutate them in place (use ``.copy()``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linear_sum_assignment

from core.analytics import add_game_state, build_sca, game_state_table, pass_motifs, sca_player_table, xg_chain
from core.xt import add_pass_xt, compute_xt_grid, tactics_table
from core.zones import goalmouth_zone, shot_zone

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
L, W = 105.0, 68.0  # pitch size in metres

PERIOD_ORD = {
    "FirstHalf": 1,
    "SecondHalf": 2,
    "FirstPeriodOfExtraTime": 3,
    "SecondPeriodOfExtraTime": 4,
    "PenaltyShootout": 5,
}
STAGE_ORDER = ["Group Stage", "Round of 32", "Round of 16", "Quarter-Finals", "Semi-Finals", "Third Place", "Final"]

PLAY = {"pass", "dribble", "touch", "shot", "chancemissed"}
DEAD = {"foul", "cornerawarded", "offsidegiven", "offsideprovoked", "card", "save"}
DEFENSIVE = {"tackle", "interception", "recovery", "clearance", "aerial", "error", "crossnotclaimed"}
SEQ_GAP_SECONDS = 15


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _match_label(r: pd.Series) -> str:
    pens = f" ({int(r.home_pens)}–{int(r.away_pens)} pens)" if r.went_to_penalties else ""
    grp = f" {r.group}" if isinstance(r.group, str) and r.group else ""
    return f"{r.match_key} · {r.stage}{grp} · {r.home_team} {int(r.home_goals)}–{int(r.away_goals)} {r.away_team}{pens}"


def _build_sequences(ev: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Detect possession sequences.

    A sequence = consecutive on-ball actions (pass / dribble / touch / shot) by the same team.
    It ends on: shot, failed action, opponent winning the ball (tackle, interception, ...),
    a dead ball (foul, corner, offside, card, save), a period change or a >15 s gap.
    """
    n = len(ev)
    mk = ev["match_key"].to_numpy()
    team = ev["team"].to_numpy()
    et = ev["event_type"].to_numpy()
    ok = (ev["outcome"].to_numpy() == "Successful")
    t = ev["t"].to_numpy(dtype=float)
    per = ev["period_ord"].to_numpy()

    seq_id = np.full(n, -1, dtype=np.int64)
    end_reason: dict[int, str] = {}
    cur = -1
    cur_team = None
    cur_match = None
    cur_per = None
    last_t = 0.0
    counter = 0

    def close(reason: str):
        nonlocal cur, cur_team
        if cur >= 0:
            end_reason[cur] = reason
        cur, cur_team = -1, None

    for i in range(n):
        if mk[i] != cur_match or per[i] != cur_per:
            close("Period end")
            cur_match, cur_per = mk[i], per[i]
        e = et[i]
        if e in PLAY:
            if cur < 0 or team[i] != cur_team or (t[i] - last_t) > SEQ_GAP_SECONDS:
                close("Gap")
                cur, cur_team = counter, team[i]
                counter += 1
            seq_id[i] = cur
            last_t = t[i]
            if e in ("shot", "chancemissed"):
                close("Shot")
            elif not ok[i]:
                close("Lost possession")
        elif e in DEAD:
            close("Stoppage")
        elif e in DEFENSIVE:
            if cur >= 0 and team[i] != cur_team and ok[i]:
                close("Turnover")
    close("Period end")

    ev = ev.assign(seq_id=seq_id)
    s = ev[ev.seq_id >= 0]
    g = s.groupby("seq_id", sort=True)

    first = g.first()
    last = g.last()
    seqs = pd.DataFrame(
        {
            "match_key": first["match_key"],
            "team": first["team"],
            "opponent": first["opponent"],
            "period_ord": first["period_ord"],
            "minute": first["minute"],
            "t_start": first["t"],
            "t_end": last["t"],
            "n_events": g.size(),
            "n_passes": g["event_type"].apply(lambda x: int((x == "pass").sum())),
            "start_x": first["x"],
            "start_y": first["y"],
        }
    )
    is_pass_last = last["event_type"] == "pass"
    seqs["end_x"] = np.where(is_pass_last & last["end_x"].notna(), last["end_x"], last["x"])
    seqs["end_y"] = np.where(is_pass_last & last["end_y"].notna(), last["end_y"], last["y"])
    seqs["duration_s"] = (seqs.t_end - seqs.t_start).clip(lower=0)
    seqs["progress_m"] = (seqs.end_x - seqs.start_x) * L / 100
    seqs["end_reason"] = pd.Series(end_reason).reindex(seqs.index).fillna("Stoppage")
    seqs["ends_in_shot"] = seqs.end_reason.eq("Shot")
    seqs.index.name = "seq_id"
    return seq_id, seqs.reset_index()


def _link_shots(ev: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Attach FotMob shot attributes (xG, goal-mouth coords, situation...) to WhoScored shot events."""
    ev_shots = ev[ev.event_type == "shot"]
    ev_groups = {k: v for k, v in ev_shots.groupby(["match_key", "team"])}
    cand_shots = shots[(~shots.is_shootout) & (~shots.isowngoal)]
    ev_idx_list: list[int] = []
    shot_idx_list: list[int] = []
    for (mk, tm), sdf in cand_shots.groupby(["match_key", "team"]):
        edf = ev_groups.get((mk, tm))
        if edf is None or edf.empty:
            continue
        sm = (sdf["minute"] + sdf["minute_added"].fillna(0)).to_numpy()[:, None]
        em = edf["minute"].to_numpy()[None, :]
        dx = (sdf["x_opta"].to_numpy()[:, None] - edf["x"].to_numpy()[None, :]) * L / 100
        dy = (sdf["y_opta"].to_numpy()[:, None] - edf["y"].to_numpy()[None, :]) * W / 100
        dist = np.hypot(dx, dy)
        dmin = np.abs(sm - em)
        same_player = sdf["player_key"].to_numpy()[:, None] == edf["player_key"].to_numpy()[None, :]
        cost = dist + 1.5 * dmin + np.where(same_player, 0, 12)
        cost = np.where(dmin > 4, 1e6, cost)
        r, c = linear_sum_assignment(cost)
        for ri, ci in zip(r, c):
            if cost[ri, ci] <= 22:
                ev_idx_list.append(edf.index[ci])
                shot_idx_list.append(sdf.index[ri])

    n = len(ev)
    cols = {
        "shot_fid": ("fotmob_shot_id", np.nan),
        "is_goal": ("is_goal", False),
        "xg": ("xg", np.nan),
        "xgot": ("xgot", np.nan),
        "shot_type": ("shotType", None),
        "situation": ("situation", None),
        "gcy": ("goalCrossedY", np.nan),
        "gcz": ("goalCrossedZ", np.nan),
        "on_target": ("isontarget", False),
        "shot_result": ("result", None),
    }
    sub = shots.loc[shot_idx_list]
    for new_col, (src, default) in cols.items():
        arr = pd.Series([default] * n, index=ev.index, dtype=object if default is None else None)
        vals = sub[src].to_numpy()
        arr = arr.astype(object) if isinstance(default, bool) else arr
        arr.loc[ev_idx_list] = vals
        if isinstance(default, bool):
            arr = arr.astype(bool)
        elif default is not None:
            arr = arr.astype(float)
        ev[new_col] = arr.to_numpy()
    ev.attrs["linked_shots"] = len(ev_idx_list)
    return ev


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading World Cup 2026 data & detecting passing sequences…")
def load() -> dict:
    matches = pd.read_csv(DATA_DIR / "dim_matches.csv", parse_dates=["kickoff_utc"])
    matches["group"] = matches["group"].fillna("")
    matches["label"] = matches.apply(_match_label, axis=1)
    matches["date"] = matches["kickoff_utc"].dt.strftime("%d %b %Y")
    matches["total_goals"] = matches.home_goals + matches.away_goals
    matches["stage"] = pd.Categorical(matches["stage"], STAGE_ORDER, ordered=True)

    players = pd.read_csv(DATA_DIR / "dim_players.csv")
    totals = pd.read_csv(DATA_DIR / "fact_player_totals.csv")
    pm = pd.read_csv(DATA_DIR / "fact_player_match.csv")
    tm = pd.read_csv(DATA_DIR / "fact_team_match.csv")

    # ---- shots -------------------------------------------------------------
    shots = pd.read_csv(DATA_DIR / "fact_shots.csv")
    shots["scorer_team"] = np.where(shots.isowngoal & shots.is_goal, shots.opponent, shots.team)
    shots["minute_total"] = shots["minute"] + shots["minute_added"].fillna(0)
    shots["zone"] = shot_zone(shots.x_opta.to_numpy(), shots.y_opta.to_numpy())
    shots["gm_zone"] = goalmouth_zone(shots.goalCrossedY.to_numpy(), shots.goalCrossedZ.to_numpy())
    shots["distance_m"] = np.hypot((100 - shots.x_opta) * L / 100, (50 - shots.y_opta) * W / 100)
    shots["stage"] = pd.Categorical(shots["stage"], STAGE_ORDER, ordered=True)
    shots["pattern"] = np.select(
        [shots.situation.eq("Penalty"), shots.situation.isin(["FromCorner", "SetPiece", "FreeKick", "ThrowInSetPiece"]),
         shots.situation.eq("FastBreak"), shots.isowngoal],
        ["Penalty", "Set piece", "Counter-attack", "Own goal"], default="Open play",
    )
    shots = shots.merge(matches[["match_key", "group"]], on="match_key", how="left")
    shots["result"] = np.select(
        [shots.is_goal & shots.isowngoal, shots.is_goal, shots.event_type.eq("Post"),
         shots.isontarget & ~shots.isblocked, shots.isblocked],
        ["Own goal", "Goal", "Hit post", "Saved", "Blocked"],
        default="Off target",
    )

    # ---- events ------------------------------------------------------------
    ev = pd.read_csv(DATA_DIR / "fact_events_xy.csv", usecols=[
        "match_key", "event_id", "minute", "second", "period", "team", "opponent", "player_key",
        "player_name", "event_type", "outcome", "x", "y", "end_x", "end_y", "is_assist", "is_key_pass",
    ])
    ev["period_ord"] = ev["period"].map(PERIOD_ORD).fillna(1).astype(int)
    ev["t"] = ev["minute"] * 60 + ev["second"].fillna(0)
    ev["ok"] = ev["outcome"].eq("Successful")
    ev = ev.reset_index(drop=True)
    # stable sort keeps source order inside the same second
    ev = ev.sort_values(["match_key", "period_ord", "t"], kind="stable").reset_index(drop=True)

    seq_id, seqs = _build_sequences(ev)
    ev["seq_id"] = seq_id

    # pass geometry (metres)
    is_pass = ev.event_type.eq("pass") & ev.end_x.notna()
    dx = (ev.end_x - ev.x) * L / 100
    dy = (ev.end_y - ev.y) * W / 100
    ev["pass_len"] = np.where(is_pass, np.hypot(dx, dy), np.nan)
    ang = np.degrees(np.arctan2(dy, dx))
    ev["pass_dir"] = np.select(
        [~is_pass, ang.abs() <= 45, ang.abs() >= 135], [None, "Forward", "Backward"], default="Sideways"
    )
    d_start = np.hypot((100 - ev.x) * L / 100, (50 - ev.y) * W / 100)
    d_end = np.hypot((100 - ev.end_x) * L / 100, (50 - ev.end_y) * W / 100)
    ev["progressive"] = is_pass & ev.ok & ((d_start - d_end) >= 10) & (ev.end_x > ev.x)

    # recipient of a pass = next player in same sequence (same team) if pass was completed
    nxt_player = ev.groupby("seq_id")["player_name"].shift(-1)
    ev["recipient"] = np.where(ev.event_type.eq("pass") & ev.ok & (ev.seq_id >= 0), nxt_player, None)

    ev = _link_shots(ev, shots)

    # sequence-level shot info
    shot_ev = ev[(ev.event_type == "shot") & (ev.seq_id >= 0)].groupby("seq_id").agg(
        shot_xg=("xg", "max"), shot_goal=("is_goal", "max"), shot_player=("player_name", "last"))
    seqs = seqs.merge(shot_ev, on="seq_id", how="left")
    seqs["shot_goal"] = seqs["shot_goal"].fillna(False).astype(bool)
    seqs.loc[seqs.shot_goal, "end_reason"] = "Goal"
    seqs["end_reason"] = seqs["end_reason"].replace({"Shot": "Shot (no goal)"})
    seqs["ends_in_shot"] = seqs.end_reason.isin(["Goal", "Shot (no goal)"])
    seqs["third_start"] = pd.cut(seqs.start_x, [-1, 33.3, 66.6, 101], labels=["Defensive third", "Middle third", "Attacking third"])
    seqs = seqs.merge(matches[["match_key", "stage"]], on="match_key", how="left")

    # ---- expected threat & tactical indicators ---------------------------------
    xt_grid = compute_xt_grid(ev, shots)
    ev["xt"] = add_pass_xt(ev, xt_grid)
    tact = tactics_table(ev, seqs)
    totals = totals.copy()
    xt_p = ev.groupby("player_key").xt.sum()
    totals["xt"] = totals.player_key.map(xt_p).fillna(0)
    totals["xt_per90"] = totals.xt / totals.minutes.replace(0, np.nan) * 90
    seqs["xt"] = seqs.seq_id.map(ev[ev.seq_id >= 0].groupby("seq_id").xt.sum()).fillna(0)

    # ---- game state, shot-creating actions, motifs ----------------------------------
    ev, timeline = add_game_state(ev, shots)
    gstate = game_state_table(ev, timeline)
    sca = build_sca(ev)
    sca_players = sca_player_table(sca, totals)
    chain = xg_chain(ev, sca)
    motifs = pass_motifs(ev)

    # ---- heat-map points, corners, transitions ------------------------------------
    heat = pd.read_csv(DATA_DIR / "fact_heatmap_xy.csv")
    heat = heat.merge(players[["player_key", "player_name", "national_team"]].rename(columns={"national_team": "team"}), on="player_key", how="left")
    heat = heat.merge(pm[["match_key", "player_key", "is_starter", "minutes", "shirt_number", "position_group", "formation"]], on=["match_key", "player_key"], how="left")
    corners = _corners(ev)
    trans = _transitions(ev, seqs)

    # ---- goals table (with build-up info) ------------------------------------
    goals = _goal_table(ev, seqs, shots)

    return dict(matches=matches, players=players, totals=totals, pm=pm, tm=tm,
                shots=shots, ev=ev, seqs=seqs, goals=goals, xt_grid=xt_grid, tact=tact, heat=heat, corners=corners, trans=trans, gstate=gstate, sca=sca, sca_players=sca_players, chain=chain, motifs=motifs, timeline=timeline)


def _corners(ev: pd.DataFrame) -> pd.DataFrame:
    """Corner kicks = passes starting in a corner arc, with the first shot by the same team in the next 12 s."""
    c = ev[(ev.event_type == "pass") & (ev.x >= 98.5) & ((ev.y <= 2) | (ev.y >= 98)) & ev.end_x.notna()].copy()
    c["ev_index"] = c.index
    c["side"] = np.where(c.y <= 2, "Right corner", "Left corner")  # y low = attacker's right
    sh = ev[ev.event_type == "shot"][["match_key", "team", "t", "xg", "is_goal", "player_name", "shot_type", "x", "y"]].rename(
        columns={"t": "shot_t", "xg": "shot_xg", "is_goal": "shot_goal", "player_name": "shot_player", "shot_type": "shot_body", "x": "shot_x", "y": "shot_y"})
    sh["t"] = sh["shot_t"]
    c = c.sort_values("t")
    sh = sh.sort_values("t")
    c = pd.merge_asof(c, sh, on="t", by=["match_key", "team"], direction="forward", tolerance=12)
    c["led_to_shot"] = c.shot_t.notna()
    c["shot_goal"] = c.shot_goal.fillna(False).astype(bool)
    c["outcome_lbl"] = np.select([c.shot_goal, c.led_to_shot, ~c.ok], ["Goal", "Shot", "Cleared / intercepted"], default="No shot")
    yrel = np.where(c.y <= 2, c.end_y, 100 - c.end_y)
    c["y_rel"] = yrel
    c["target"] = np.select(
        [(c.end_x < 88) | (c.pass_len < 15),
         (c.end_x >= 94.8) & (yrel >= 36.5) & (yrel < 50), (c.end_x >= 94.8) & (yrel >= 50) & (yrel <= 63.5),
         (c.end_x >= 84.3) & (yrel >= 36.5) & (yrel <= 63.5),
         (c.end_x >= 84.3) & (yrel < 36.5), (c.end_x >= 84.3) & (yrel > 63.5)],
        ["Short / edge of box", "Six-yard – near", "Six-yard – far", "Penalty-spot zone", "Near-side box", "Far-side box"], default="Other")
    return c.reset_index(drop=True)


def _transitions(ev: pd.DataFrame, seqs: pd.DataFrame) -> pd.DataFrame:
    """Sequences that start within 8 s of the same team winning the ball (tackle / interception / recovery)."""
    win = ev[ev.event_type.isin(["tackle", "interception", "recovery"]) & ev.ok][["match_key", "team", "t", "x", "y", "event_type", "player_name"]]
    win = win.rename(columns={"x": "win_x", "y": "win_y", "event_type": "win_type", "player_name": "win_player", "t": "win_t"})
    win["t_start"] = win["win_t"]
    sq = seqs.sort_values("t_start")
    win = win.sort_values("t_start")
    out = pd.merge_asof(sq, win, on="t_start", by=["match_key", "team"], direction="backward", tolerance=8)
    out = out[out.win_t.notna()].copy()
    out["gap_s"] = out.t_start - out.win_t
    return out.reset_index(drop=True)


def _goal_table(ev: pd.DataFrame, seqs: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    g = shots[shots.is_goal & ~shots.is_shootout].copy()
    ge = ev[(ev.event_type == "shot") & ev.is_goal & (ev.shot_fid.notna())].copy()
    ge["shot_fid"] = ge["shot_fid"].astype("int64")
    ge = ge.rename(columns={"index": "ev_idx"})
    ge["ev_idx"] = ge.index
    seq_info = seqs.set_index("seq_id")
    g = g.merge(ge[["shot_fid", "ev_idx", "seq_id"]].rename(columns={"shot_fid": "fotmob_shot_id"}),
                on="fotmob_shot_id", how="left")

    # assist = the last pass flagged is_assist (or last pass by a team-mate) in the sequence before the shot
    assists, n_passes, s_x, s_y, dur, a_x, a_y, a_ex, a_ey = [], [], [], [], [], [], [], [], []
    for _, r in g.iterrows():
        if pd.isna(r.ev_idx) or r.seq_id < 0 or pd.isna(r.seq_id):
            assists.append(None); n_passes.append(np.nan); s_x.append(np.nan); s_y.append(np.nan); dur.append(np.nan)
            a_x.append(np.nan); a_y.append(np.nan); a_ex.append(np.nan); a_ey.append(np.nan)
            continue
        seq_ev = ev[ev.seq_id == r.seq_id]
        before = seq_ev[seq_ev.index < r.ev_idx]
        passes = before[before.event_type == "pass"]
        a = passes[passes.is_assist]
        if a.empty and not passes.empty:
            cand = passes[(passes.player_name != r.player_name) & passes.ok]
            a = cand.tail(1)
        a = a.tail(1)
        if not a.empty:
            a = a.iloc[0]
            assists.append(a.player_name); a_x.append(a.x); a_y.append(a.y); a_ex.append(a.end_x); a_ey.append(a.end_y)
        else:
            assists.append(None); a_x.append(np.nan); a_y.append(np.nan); a_ex.append(np.nan); a_ey.append(np.nan)
        n_passes.append(len(passes))
        s_x.append(seq_info.loc[r.seq_id, "start_x"]); s_y.append(seq_info.loc[r.seq_id, "start_y"])
        dur.append(seq_info.loc[r.seq_id, "duration_s"])
    g["assist_player"] = assists
    g["buildup_passes"] = n_passes
    g["seq_start_x"], g["seq_start_y"], g["buildup_s"] = s_x, s_y, dur
    g["assist_x"], g["assist_y"], g["assist_end_x"], g["assist_end_y"] = a_x, a_y, a_ex, a_ey
    g["pattern"] = np.select(
        [g.situation.eq("Penalty"), g.situation.isin(["FromCorner", "SetPiece", "FreeKick", "ThrowInSetPiece"]),
         g.situation.eq("FastBreak"), g.isowngoal],
        ["Penalty", "Set piece", "Counter-attack", "Own goal"], default="Open play",
    )
    return g.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Query helpers
# --------------------------------------------------------------------------- #
def match_events(data: dict, match_key: str) -> pd.DataFrame:
    ev = data["ev"]
    return ev[ev.match_key == match_key]


def goal_buildup(data: dict, goal_row: pd.Series) -> pd.DataFrame:
    """Events (passes, dribbles, the shot) forming the build-up of a goal.

    If the sequence is very short (e.g. a free kick / corner after a stoppage), the previous
    sequence of the same team (<=20 s earlier) is prepended so the move has context.
    """
    ev = data["ev"]
    if pd.isna(goal_row.get("ev_idx")):
        return ev.iloc[0:0]
    ev_idx = int(goal_row["ev_idx"])
    sid = int(goal_row["seq_id"])
    seq = ev[(ev.seq_id == sid) & (ev.index <= ev_idx)]
    if (seq.event_type == "pass").sum() < 2:
        # only extend backwards over a dead ball (free kick / corner / throw-in restart)
        seqs = data["seqs"]
        m = ev[(ev.match_key == goal_row.match_key) & (ev.team == goal_row.team)]
        prev = m[(m.index < seq.index.min()) & (m.seq_id >= 0) & (m.seq_id != sid)]
        if not prev.empty:
            psid = int(prev.iloc[-1].seq_id)
            reason = seqs.loc[seqs.seq_id == psid, "end_reason"].iloc[0]
            pseq = ev[(ev.seq_id == psid)]
            if reason in ("Stoppage", "Gap") and seq.iloc[0].t - pseq.iloc[-1].t <= 20:
                seq = pd.concat([pseq, seq])
    return seq
