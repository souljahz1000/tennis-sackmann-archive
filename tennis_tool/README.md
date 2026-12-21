# Tennis sets / total-games tool

Files
- tennis_model.py  exact point-by-point Markov model (match win, set count, total games)
- backtest.py      walk-forward backtest on Sackmann-format ATP/WTA CSVs
- model2.py        tuned model (surface stats, decay, serve-strength uncertainty, calibration)
- ao_picks.py      pick generator for a list of upcoming matches
- best_params.json tuned settings (tuned on 2023-24, checked on 2025-26)

Data: reads atp/atp_matches_YYYY.csv and wta/wta_matches_YYYY.csv from the repo (run from the repo root).

Run
  python3 tennis_tool/ao_picks.py --data . --matches ao_matches_demo.csv --cap 0.88 --out picks.md
Matches file columns: tour,player_a,player_b,surface,best_of,round,level
