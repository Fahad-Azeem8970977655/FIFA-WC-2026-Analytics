# ⚽ FIFA World Cup 2026 – Analytics Dashboard (Streamlit)

Full-stack football analytics app built on the merged FotMob + SofaScore + event-level dataset
(104 matches · 159,857 on-ball events · 2,630 shots with xG).

## Light & dark themes
The dashboard follows your system / Streamlit theme and is designed to be clear in both: cards, scoreboards, pills and every chart (text, grid, reference lines) adapt automatically, pitches stay green with white lines, and the brand colours are mid-tones that read on white and on dark navy. Switch any time with **⋮ → Settings → Theme** (Light / Dark / Use system setting). Text/background pairs meet WCAG AA contrast (≥ 4.5:1).

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
`requirements.txt` now includes **scikit-learn** (used by the 🔮 Match Predictor's ML models). The app opens on the **🏠 Home** page.

The first start takes ~10 s (CSV loading, possession-sequence detection and shot↔event linking are cached afterwards).

## Pages (41 + Home, grouped in the sidebar)
**🏠 Home** – hero banner (trophy + official guide cover from `assets/`), KPI cards in a card template style, highlights, two overview charts and quick-launch buttons.

**🏆 Tournament**
| Page | What you get |
|---|---|
| Tournament Overview | Champion, KPIs, group tables, knockout results, Golden Boot, assists, attack-vs-defence profile, all-goals heat-map |
| 🏅 Awards & Best XI | Golden Boot / Ball / Glove, best young player, top creator; **Team of the Tournament drawn on the pitch** (4 formations); leaderboards; super-subs |
| 🎲 Result Simulator | **What was deserved?** Exact scoreline / win-draw-loss probabilities from every shot's xG, scoreline heat-map, biggest upsets, team luck table |
| 🔮 Match Predictor | **Run button**: if/else rule model + ML (logistic regression / random forest / gradient boosting) predict every match from pre-match stats only, then compare with the real results (accuracy, confusion matrices, log-loss, match-by-match ✅/❌, any-fixture predictor) |
| ⭐ Best Matches | **Excitement index** for all 104 games (goals, xG, lead changes, late goals, closeness…), match profile radar, similar matches, comebacks |
| 📈 Power Rankings | Elo ratings through the tournament, **xPts (Poisson) vs actual points – luck index** |
| 🥇 Bracket & Path | Knockout bracket inferred from results, team path highlight, xG for/against along the road |

**🔥 Pitch Atlas** (new – pitch-first)
| Page | What you get |
|---|---|
| 🔥 Heatmap Atlas | Heat-maps for 14 event types (passes, touches, dribbles, shots, tackles, recoveries, aerials, fouls, turnovers, key passes…) for any team / player / match; smooth, zone-% or contour style; side-by-side and **difference maps**; provider tracking-style presence heat, match by match |
| ➡️ Pass Arrow Atlas | Every pass as an arrow – filter by outcome, direction, length, xT, pass type (progressive, key, into box, long, switch…) and start region; 8 colour modes; arrow width by xT or length; **receiving map**; **zone-to-zone lane flow**; origin vs destination heat |
| 🎯 Delivery Maps | Crosses, cutbacks, long balls and switches of play: arrows coloured by impact (led to shot / goal), landing heat, deliverers & targets, landing zones, team comparison |
| 🧱 Defensive Atlas | Defensive-action heat, line height, **where opponents attack you** (flipped heat + shots conceded), duel-success map, line height by period, league comparison |
| 🗺️ Territory & Dominance | Zone-by-zone control map for any match and time window, 6-window timeline, control curve, pass-flow field per team, heat difference |
| 🪪 Player Pitch Card | Six pitch panels per player (heat, passes, creative passes, shots, defending, turnovers) + strengths; one-click shareable HTML card |

**🏟️ Matches & Tactics**
| Page | What you get |
|---|---|
| Match Centre | Any of the 104 matches: stats, xG race, passing sequences (colour modes + replay), shots & goal mouth, Goal Anatomy, pass networks, line-ups |
| 🎬 Match Story | **Win-probability graph** (Poisson/Skellam on xG, updates minute by minute), **animated replay** of passes, shots and goals, one-click **downloadable HTML match report** |
| 🧭 Pitch Studio | Zone explorer (presets / sliders / drag-a-box), pass-flow field, sonars, channels & Zone 14, average formation + territory control, transitions |
| 🧪 Tactics Lab | xT model, momentum, field tilt, PPDA, defensive line, high turnovers, tactical profiles |
| ⚽ Goal Analysis | Strike origin → goal-mouth, Sankey flows, zones, build-ups, goal gallery |
| 🧱 Chance Creation | **Shot-creating (SCA) & goal-creating actions**, xGChain / xGBuildup, creation maps, creator → finisher pairs, 3-pass chains, give-and-goes, PageRank passing hubs |
| 🎚️ Game State | Possession, tempo, xG, press and territory when **leading / level / trailing**; who chases a game, who parks the bus |
| 🚩 Set Pieces | Corners, free kicks, penalties & shoot-outs |
| ⚠️ Errors & Turnovers | Errors and failed passes linked to shots conceded within 10 s, cost of losing the ball by zone, error-prone players and teams |
| 🔁 Substitutions | Impact of each change: xG difference, possession, tilt and xT in the 15 min before vs after, by minute / position / game state / team |
| 🔄 Counter-Press | Ball losses linked to regains within 1–5 s, regain maps, success by zone, team ranking, who wins it back |
| 🥅 Finishing & Placement | xG vs **xGOT** (placement quality), best placers, goal-mouth maps, team & body-part views |
| 🧮 xG Model Lab | **In-house xG model** (distance, angle, body part, situation) vs provider xG: AUC / Brier / calibration, xG surface, xG calculator, finishing over/under-performance |
| 🟨 Discipline & Duels | Foul & card maps, aerial/tackle duels, offside maps, team and player tables |

**🛡️ Teams & Squads**
| Page | What you get |
|---|---|
| Team Explorer | Record, shots for/against, passing style, goal build-ups, match log, squad |
| 🧭 Team Style & Form | **Style DNA** clusters (16 indicators), form tracker (team & player), schedule / rest-days / extra-time fatigue analysis |
| ⚖️ Head-to-Head | Team vs team and player vs player radars |
| 🌍 Squad Intelligence | Age, height, market value, clubs, value-vs-performance “bargain index”, demographics |

**👤 Players**
| Page | What you get |
|---|---|
| Player Explorer | Profile, radar, heat-maps (events + provider tracking points), shots, passes, match log |
| 🧬 Player Profiling | Report card with 7 skill areas, 30 percentile metrics, strengths / development areas, **data-driven archetypes (k-means)** |
| 🏃 Physical & Carries | Distance, sprints, high-speed running, progressive carries, team physical output |
| 🧤 Goalkeeper Lab | Shots faced, placement, save % by zone, goals prevented, distribution, penalties faced, league table |
| 🎮 Fantasy | Editable scoring rules, leaderboards, **optimal XI under a budget** (integer programme), points anatomy |
| 🧭 Player Roles | Roles detected from heat-map positions (full-back, holding mid, false nine…), role map, profiles, role twins |
| 🔍 Scouting Hub | Role rankings, similarity map, goalkeeper table, CSV export |

**🗃️ Data**
| Page | What you get |
|---|---|
| 🧪 Data Quality | Completeness, scoreline checks, shot↔event linkage, provider rating agreement |
| 🗃️ Data Explorer | Browse / filter / chart / download any of 12 tables |
| ℹ️ Methodology | Definitions & caveats |

## Project layout
```
app.py                 entry point + navigation
core/data.py           loading, sequence detection, shot↔event linking, goal table (cached)
core/viz.py            pitch, pass/sequence arrows, shot map, goal mouth, heat, network, charts
core/analytics.py      game state, win probability, SCA / xG chain, motifs, xG model, fantasy optimiser
core/metrics.py        profile metric groups, percentiles, k-means
core/xt.py             xT model + tactical metrics (PPDA, field tilt, line height…)
core/zones.py          shot-origin & goal-mouth zones
core/ui.py             CSS theme, KPI cards, scoreboard
views/*.py             one module per page
data/*.csv             source tables (only the ones the app needs)
.streamlit/config.toml dark theme
```

## Key definitions
* **Sequence** – consecutive on-ball actions of one team; ends on a shot, failed action, turnover, dead ball, period end or >15 s gap.
* **Progressive pass** – completed pass moving the ball ≥ 10 m closer to goal.
* **Goal-mouth view** – shooter's perspective, 7.32 m × 2.44 m, 3×3 zones.
* Coordinates: Opta 0–100 frame, rescaled to 105 × 68 m. Away team is mirrored in match views.

Docker: `docker build -t wc2026 . && docker run -p 8501:8501 wc2026`.

Requires Streamlit ≥ 1.50 (uses `width="stretch"`).

## Project layout notes
- `assets/` – images used by the Home page (`trophy.jpg`, `official_guide.jpg`). They are © FIFA / the publisher; check usage rights before publishing publicly, or replace them with your own files of the same names.
- `views/home.py` – Home page (hero, KPI cards, highlights, quick-launch buttons). `views/predictor.py` – rule-based + ML match predictor with a backtest against the real results.
- **Chart hygiene** – every chart goes through `ui.tidy()` in `core/ui.py`, which keeps the title above the legend above the plot, adds missing axis titles (value axis from the chart or series name, category axis such as Team / Player / Match / Minute band inferred from the data) and stops axis titles overlapping tick labels. Add a new chart with `ui.plot(fig)` and it gets this automatically.
