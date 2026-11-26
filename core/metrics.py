"""Shared player-metric definitions, percentiles and a small k-means for archetypes."""
from __future__ import annotations

import numpy as np
import pandas as pd

PROFILE_GROUPS: dict[str, list[tuple[str, str, bool]]] = {  # group -> [(label, column, per90?)]
    "Attacking": [("Goals", "goals", True), ("xG", "xg", True), ("Shots", "shots", True), ("Shots on target", "shots_on_target", True), ("Box touches", "fm_touches_in_opposition_box", True)],
    "Creativity": [("xA", "xa", True), ("Chances created", "fm_chances_created", True), ("Big chances created", "fm_big_chances_created", True),
                   ("Passes into box", "ss_passes_into_penalty_area", True), ("Key passes", "ss_key_passes", True)],
    "Passing": [("Passes completed", "passes_completed", True), ("Pass accuracy %", "pass_accuracy_pct", False), ("Final-third passes", "fm_passes_into_final_third", True),
                ("Progressive passes", "ss_progressive_passes", True), ("Switches of play", "ss_switches_of_play", True)],
    "Carrying & dribbling": [("Progressive carries", "ss_progressive_carries", True), ("Dribbles won", "fm_successful_dribbles", True),
                             ("Carry distance", "ss_total_ball_carries_distance", True), ("Fouls won", "fm_was_fouled", True)],
    "Defending": [("Tackles", "fm_tackles", True), ("Interceptions", "fm_interceptions", True), ("Clearances", "fm_clearances", True),
                  ("Recoveries", "fm_recoveries", True), ("Aerials won", "fm_aerial_duels_won", True), ("Duels won", "fm_duels_won", True)],
    "Physical": [("Distance (km)", "ss_kilometers_covered", True), ("Sprints", "ss_number_of_sprints", True), ("High-speed running (km)", "ss_meters_covered_high_speed_running_km", True)],
    "Threat (xT)": [("xT added", "xt", True)],
}
GROUP_COLORS = {"Attacking": "#f97316", "Creativity": "#fbbf24", "Passing": "#22d3ee", "Carrying & dribbling": "#a78bfa",
                "Defending": "#22d3a6", "Physical": "#60a5fa", "Threat (xT)": "#f472b6"}


def all_metrics() -> list[tuple[str, str, str, bool]]:
    return [(g, lbl, col, p) for g, items in PROFILE_GROUPS.items() for (lbl, col, p) in items]


def per90_frame(totals: pd.DataFrame) -> pd.DataFrame:
    """One column per metric label (per-90 where defined); NaN counts are zeros (providers omit zero stats)."""
    out = totals[["player_key", "player_name", "national_team", "position_group", "minutes", "club", "rating_avg"]].copy()
    mins = totals.minutes.replace(0, np.nan)
    for _, lbl, col, p90 in all_metrics():
        v = totals[col].fillna(0)
        out[lbl] = v / mins * 90 if p90 else totals[col]
    return out


def percentile_table(frame: pd.DataFrame, player_key: str, min_minutes: int = 180) -> pd.DataFrame:
    row = frame[frame.player_key == player_key].iloc[0]
    pool = frame[(frame.position_group == row.position_group) & (frame.minutes >= min_minutes)]
    recs = []
    for g, lbl, col, p90 in all_metrics():
        v = row[lbl]
        if pd.isna(v):
            continue
        s = pool[lbl].dropna()
        pct = ((s < v).mean() + 0.5 * (s == v).mean()) * 100 if len(s) else np.nan
        recs.append(dict(group=g, metric=lbl, value=float(v), pct=float(pct)))
    return pd.DataFrame(recs)


def kmeans(X: np.ndarray, k: int, n_init: int = 8, iters: int = 60, seed: int = 7):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        cent = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            d = np.linalg.norm(X[:, None] - cent[None], axis=2)
            lab = d.argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        inertia = (np.linalg.norm(X - cent[lab], axis=1) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab, cent)
    return best[1], best[2]
