# CPER True USDJPY — confirmed Sweep/BOS/FVG/volatility-compression study, 2026-12-17
**予備検証。実取引なし。正式合格ではない。**

## Data and reproducibility
A: HistData Generic ASCII Bid M1, 13 USD/JPY common-currency pairs for 2025; fixed EST converted by +5h to UTC. Source https://www.histdata.com/download-free-forex-data/ ; files previously acquired via ordinary public form. 4,830,079 source rows, 1,560 duplicate-timestamp rows discarded (all rows belonging to duplicate times), 4,828,519 remaining; USDJPY 371,583 rows 2025-01-01 22:04 to 2025-12-31 21:57 UTC. B: prior cached Yllvar/fx-historical-data revision 4e694887c7f63d7e2c15a66aeebc4f45450cb381, 29 Parquet OHLCV source files x 200,000 (5.8M source rows). Use only dates >=2026-01-01 for evaluation, no overlap with A. 29 files audited; only 13 common-currency pairs used for signals in both sources to keep the hypothesis comparable. Quote side not independently verified for B. No invented bars, no forward-fill of price data. Hashes in coverage.csv. Source B GOLD and remaining cross pairs are audited, not inputs of this particular model. Raw files not copied to repo.
New direct ASK acquisition attempt USDJPY 2025-01-02: HTTP 503; no retries, no new quote download. Reused previously acquired Dukascopy tick files USDJPY 2026-04-07 06–18 UTC, 13 hours and 55,166 records. Hashes in tick_coverage.csv; no raw redistributions.

Replay from repo root:
```sh
python -m pip install numpy pandas pyarrow numba
python results/currency_flow/exit_barriers_histdata_20261216/histdata_acquire.py --years 2025 --budget 13
python results/currency_flow/two_sided_20261216/download.py
python results/currency_flow/lead_residual_20261216/download_extra.py
D=results/currency_flow/sweep_regime_20261217
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$D/study.py" --hist histdata_raw --parquet alt_data --out "$D"
python "$D/path_audit.py" --hist histdata_raw --parquet alt_data --out "$D"
# If prior local tick files available (see tick_coverage.csv exact filenames/hashes):
python "$D/tick_replay.py" --ticks /path/to/previously-acquired/ticks --out "$D"
```

## Design
USDJPY excluded from strength calculations. Nested EUR GBP AUD NZD CHF CAD sets k=3/4/5/6; USD and JPY opposite signs independently, agreement 50%, 2/3, 5/6 and 100%, 5/15/30/60m log returns on exact consecutive minute grids. USDJPY CPER M1 and completed M5 are optional separate controls. Sweep is prior 10-bar extremum exceeded then reclaimed with directional close; BOS confirmed close beyond prior 10-bar extremum; compression BOS requires prior 15/120 TR ratio <.75; FVG is a three-candle price gap with first revisit/rejection within 15 minutes. FVG first touch invalidates the active gap; latest detected gap supersedes older gap. These are explicit proxy definitions, not evidence of institutional order flow. No actual volume used.
Entry signal at confirmed M1 close, next scheduled open, cancel if missing. All exit decisions on completed M1 bars; fixed 15/30/60 minute, max 60 minute with opposite/neutral strength or half-strength shrink, max 60 with 2x prior 30-minute ATR stop (minimum 3 pips) and 2R TP, max 60 with 10 pip stop/20 pip target. Stops/targets based on completed close, not simulated intrabar fills; can exceed thresholds. Gaps exit next observed open. Positions with unobservable phase-boundary outcomes censored; no subsequent position in that phase. One position/model, no averaging. Initial capital 1,000,000 JPY conceptual; 0.01 standard lot = 10 JPY/pip. Assumed all-in 2.4 pips (not XM actual), selected stress 0/1 pips and +1 minute latency. No slippage, swaps, actual margin or LC simulation. Worst bar mark and closed drawdown are proxies, not full floating DD.
A phases: train Jan-Jun, validation Jul-Sep, final Oct-Dec. Select per trigger family separately with/without flow by best validation PF, minimum 100 trades in both train/validation. B Jan-May 2026 frozen-config robustness evaluation. Both periods have been used in earlier research; not globally unseen. 3,112 strategy/exit configurations, grid at cost 2.4 pips across 3 phases; not 3,112 independent strategies. 42,975 selected ledger rows across model/latency repeats. 192 horizon path aggregates (1/3/5/10/15/30m, on selected executed cohort, consecutive data only, not used for selection). Chronology, prices, costs and per-model nonoverlap asserted. No walk-forward or actual 6-year analysis in this study.

## Actual results
Selected at 2.4 pips, 2025 final / 2026 robustness:
- Flow BOS 222 / 330 trades, PF .8930 / .6923, win 42.79% / 41.21%, PnL -1,583 / -8,691 JPY. 60m return, all six unanimous, CPER M1/M5, hold 60m. +1min delay PF .9260 / .7054. Cost-free PF 1.314 / .968. 1 pip PF 1.117 / .841. 
- Flow FVG 165 / 191 trades, PF .7300 / .7114, PnL -3,248 / -4,319 JPY.
- Flow Sweep 157 / 214, PF .5998 / .6155.
- Flow compression BOS 130 / 165, PF .3850 / .4595.
- No configuration in 2025 final with >=100 trades and PF2, even the best hindsight case PF .9469 at n=138 and -429 JPY. All validation-selected variants negative on both evaluation partitions. Strength adds some value vs controls but no robust net edge. Concurrent five-minute cross strength correlation .99810 (A) and .99795 (B), strictly subsequent 5m -.02225 and -.00673 (overlapping descriptive samples); triangles not independent.
- B flow BOS cohort, 30m mean MFE 10.213 pips, MAE 10.046 pips, mean gross .258 pips (330 events); 2.4 pip cost overwhelms. Actual selected 60m hold different from event paths.
- Actual tick endpoint replay: 26 eligible selected bar-trade records, 24 matched entry/exit within 5s. All are control models (no flow signal cohort matched). Median observed spread over all 55,166 ticks .5 pip. 0 of matched trades have continuous interquote intervals <=10s, so endpoint-only assessment; no intratrade path or real fill guarantee. Control BOS 11 trades actual spread included PF .794, -110 JPY before commission; assumed additional 1pip commission PF .636, -220 JPY. Other control samples small and negative. Tick replay uses target quotes from another source than M1 triggers, so feed differences matter.
Uncompleted: 6-year new model, actual Bid/Ask across 28 pairs/GOLD, full covariance correction, full network models (earlier study), AVWAP, walk-forward, actual XM spread/fees, margin/LC and maximum total floating losses. No PF2 candidate, no completion claim.
