"""About / methodology page."""
from __future__ import annotations

import streamlit as st

from core import ui


def render(data):
    st.title("ℹ️ Methodology & Data Notes")
    ev, sq, g = data["ev"], data["seqs"], data["goals"]
    ui.kpi_row([
        ("Matches", len(data["matches"]), "M001 – M104", True),
        ("Event rows", f"{len(ev):,}", "WhoScored-style x,y events"),
        ("Shots", f"{len(data['shots']):,}", "FotMob shot map with xG"),
        ("Sequences detected", f"{len(sq):,}", "possession chains"),
        ("Goals linked to a move", f"{int(g.ev_idx.notna().sum())}/{len(g)}", "shot ↔ event matching"),
    ])
    st.markdown("""
### How the analysis is built

**Coordinates.** Event data uses the Opta-style 0–100 frame (attacking toward x = 100). The dashboard rescales to a 105 × 68 m pitch so
distances are in metres. In the Match Centre the away team is mirrored so both teams share one pitch.

**Possession / passing sequences.** Events are ordered by period and clock. A sequence is a run of consecutive on-ball actions
(pass, dribble, touch, shot) by one team. It ends when: a shot is taken, an action fails, the opponent wins the ball
(tackle, interception, recovery, clearance, aerial, error), the game stops (foul, corner, offside, card, save), the period ends or there is a gap of more than 15 seconds.
The receiver of a completed pass is the next player in the same sequence (the source's `pass_recipient` column is empty).

**Pass types.** *Progressive* = completed pass that moves the ball ≥ 10 m closer to the opponent goal. *Key pass* / *assist* flags come from the source data.
Direction: Forward (±45° of the goal direction), Backward, Sideways.

**Shot ↔ event linking.** Shots (FotMob: xG, xGOT, body part, goal-mouth coordinates) are matched to the shot events (WhoScored-style x,y) by team, minute,
player and location using an optimal assignment, which gives each goal its build-up move and assister.
Own goals have no on-ball sequence and are excluded from strike-origin maps.

**Goal-mouth view.** `goalCrossedY/Z` are plotted from the shooter's perspective (goal 7.32 m × 2.44 m) and split into a 3 × 3 grid.

**Shot origin zones.** Six-yard box · Central box · Box – right/left side · Wide/byline · Edge of box (≥ 70 on the 0–100 scale) · Long range.

**Expected Threat (xT).** A 16 × 12 grid; each cell's value = P(shot)·xG + P(move)·Σ P(move to cell')·xT(cell'), solved iteratively from this tournament's
own passes and shots. A completed pass is worth xT(end) − xT(start). Carries are not included (no carry coordinates in the source).

**Tactical metrics.** Field tilt = share of final-third passes. PPDA = opponent passes in their own 60% ÷ tackles, interceptions and fouls by the pressing team in that zone.
Defensive line = median x of tackles, interceptions and clearances. High turnovers = tackles/interceptions/recoveries won in the final third.

**Scouting.** Role scores average per-90 percentiles of role-specific metrics; similarity = cosine distance on z-scored per-90 profiles within a position group.

**Pitch Studio.** Regions are in Opta 0–100 units (y low = attacker's right). *Entries* = completed passes starting outside and ending inside the region.
Pass-flow arrows are the mean pass vector per grid cell. Sonars bin pass angles into 15° sectors (0° = towards goal). Average positions come from the tracking-style
heat-map points (all presence), pass origins (in possession) or defensive actions (out of possession); territory control assigns each pitch point to the nearest average player (opponent mirrored).

**Set pieces & transitions.** Corners = passes starting in a corner arc; the outcome is the first shot by the same team within 12 s. A transition = a sequence that starts within 8 s
of the same team winning the ball (tackle, interception, recovery).

**Player profiling.** 30 per-90 metrics in 7 areas (attacking, creativity, passing, carrying, defending, physical, xT) are ranked as percentiles against players of the same
position group with ≥ 180 min. Archetypes = k-means (k chosen by you) on z-scored per-90 metrics. Missing provider counts are treated as zero.

**Power rankings.** Elo: K = 60, goal-difference multiplier, neutral venues, everyone starts at 1500. xPts: independent Poisson goals from each side's xG.

**Bracket.** Knockout links are inferred by matching each winner to its next-round match. **Goalkeepers.** Shots faced = opponents' shots in matches where the keeper played ≥ 45 min.

**Game state.** Leading / level / trailing at each event using exact goal times (linked shot events) with minute fallback; minutes per state are summed per match.
**Win probability.** Remaining goals ~ Poisson with rates from each side's xG for/against (blended with in-match xG); the goal-difference distribution is Skellam.
**SCA / GCA.** The two successful passes or dribbles before a shot (≤ 12 s, same sequence). xGChain credits every involved player; xGBuildup excludes the shooter and final passer.
**xG model.** L2-regularised logistic regression on distance, distance², shot angle, body part and situation; evaluated on 20% of matches held out.
**Turnover cost.** Errors / failed passes / lost dribbles linked to the opponent's next shot within 10 s. **Style DNA.** k-means on 16 z-scored indicators.
**Fantasy.** Points from goals, assists, clean sheets (60+ min), saves, cards, missed penalties and own goals; optimal XI via integer linear programming.

**Pitch Atlas.** Heat-maps are Gaussian-smoothed 2-D histograms in the team's own attacking frame; difference maps subtract two volume-normalised heat-maps.
Territory dominance compares each side's share of actions per zone (away mirrored). Deliveries are geometric: *crosses* start wide in the final third and end in the central area, *cutbacks* start near the byline and travel back,
*long balls* ≥ 35 m forward, *switches* ≥ 30 m across the pitch width.

**Themes.** Theme is read from Streamlit (`st.context.theme`); `core/viz.py` holds the light/dark chart palette (`THEMES`) and `core/ui.py` the matching CSS. Exported HTML reports/cards are always dark.

**Result simulator.** Each shot scores with probability = its xG; goal totals are the exact Poisson-binomial convolution; own goals are fixed goals.
**Excitement index.** Weighted, min-max scaled blend of goals, xG, shots, big chances (xG ≥ 0.3), lead changes, late goals, xG closeness and shoot-outs.
**Substitutions.** On-time = a bench player's first event; impact = (after − before) over matched 15-minute windows (≥ 8 min each side). **Counter-press.** Loss = failed pass/dribble/touch; regain = own tackle/interception/recovery within N s.
**Finishing.** Placement gain = xGOT − xG on on-target non-penalty shots. **Roles.** Rule-based on average position, width and depth vs the player's position group (heat points; ≥ 180 min).

### Caveats
* PPDA uses only tackles, interceptions and fouls (no pressures in the source), so values run higher than commercial PPDA.
* Event data comes from a different provider than shot / player statistics, so tiny differences (a few shots) are expected.
* Sequence detection is heuristic – tackles and recoveries are inferred from event order, which can occasionally split or merge a move.
* Shoot-out kicks are excluded from xG and origin maps; own goals are credited to the benefiting team in scorelines.
* `pass_recipient` and `xT` are empty in the source; recipients are inferred as described above.
""")
