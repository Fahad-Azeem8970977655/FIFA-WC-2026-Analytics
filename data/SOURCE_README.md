# World Cup 2026 – merged FotMob + SofaScore dataset

Tables (all CSV, UTF-8; the same tables are in wc2026_merged.xlsx):
| file | grain | rows |
|---|---|---|
| dim_matches | one row per match (M001–M104), with FotMob + SofaScore ids | 104 |
| dim_players | one row per player (P0001…), with both ids, bio, club, value | 1,039 |
| fact_player_match | one row per player per match (players who played) | 3,288 |
| fact_player_totals | tournament totals / per-90 / average ratings per player | 1,039 |
| fact_shots | every shot (FotMob shot map) with xG, xGOT, coordinates | 2,630 |
| fact_team_match | one row per team per match, both sources side by side | 208 |
| fact_team_stats_long | every team stat, per period and source | 25,075 |
| fact_events_xy | one row per on-ball event with x,y (and end_x,end_y for passes) | 159,857 |
| fact_heatmap_xy | touch-map points with x,y,intensity | 137,452 |

Conventions
* Columns without a prefix are unified (FotMob value first, SofaScore as fallback).
* `fm_` = FotMob column, `ss_` = SofaScore column. Source-specific stats keep their prefix.
* Team names use one spelling (see team_name_map.csv).
* `minutes` follows FotMob (90 minus the minute a sub came on). SofaScore counts stoppage time
  for late subs, so it is 6–12 min higher in ~5% of rows (`minutes_source_conflict`).
  `minutes_basis` says which source supplied the number (66 rows come from SofaScore only).
* SofaScore rating 0 means "no rating" and is set to missing.
* England v Croatia (M022) and Brazil v Japan (M074) were recovered from public FotMob match-detail payloads.
  Their player rows, shot maps and team-level FotMob statistics are included. For these two matches the long
  team-stats table has FotMob rows for period ALL only (no 1ST/2ND half split) and `home_raw`/`away_raw`
  hold the plain number (no "(68%)" suffix).
* Goals are in-play only; shoot-out goals are in `home_pens` / `away_pens` on dim_matches.
  fact_shots contains the shoot-out kicks too: filter with `is_shootout == False` for shot maps / xG.
* merge_report.txt lists every check; data_dictionary.csv lists every column with % missing.
* Re-run: `python build_merged.py <fotmob_dir> <sofascore_dir> <out_dir>`; then `python fix_wc2026_data.py --input ... --output ...`

## Coordinates
`fact_events_xy` and `fact_heatmap_xy` use the Opta-style 0–100 pitch frame (attacking toward x = 100, y = 0 at the bottom).
`fact_shots` keeps its original x, y in metres (105 × 68). The added columns `x_opta`, `y_opta`,
`blocked_x_opta`, `blocked_y_opta` put shots on the same 0–100 frame (verified against the event table: median error < 1).
`fact_events_xy.pass_recipient` and `xT_or_value_if_provided` are empty in the source.
`player_key` is missing for ~7.6% of events / heatmap points (players not matched to the roster).

## Known limitations
* Mohamed Naceur Almanai (Qatar) is SofaScore-only in 3 matches (fm_ columns empty).
* 39 unmatched FotMob lineup records in M022/M074 are unused substitutes.
