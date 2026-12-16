# CPER Currency Flow and HistData 6 calendar year baseline (2026-12-16)
## Experiment A: new 583-condition barrier/exit study
Existing project price data: Yllvar/fx-historical-data rev 4e694887c7f63d7e2c15a66aeebc4f45450cb381, 13 M1 cross pairs, 200000 USDJPY bars, 2025-11-12 to 2026-05-28. SHA256s in half_year/coverage.csv. No known Bid/Ask quote side; no execution quotes or order flow. 4 windows (5/15/30/60m), breadth 4/5/6 of 6 separately for USD and JPY, fresh flow, CPER M1+M5 alignment, fully confirmed SMA4 reclaim, combinations, and CPER+MA4 alone. M5 direction only available after the M5 close. 12 exits (fixed 30/60m; strength exit; both leg failure; fixed stop/target variants; ATR barriers). Fixed decisions on completed M1, entry following open. No overlaps. Intrabar stop/target ambiguity resolves stop first; stop gaps at observed open, target assumed filled at target. Missing prices never filled, gap triggers exit at next observed open; phase boundary trades with no observable outcome censored. One 0.01 standard lot (10 JPY/pip); assumed all-in round trip 0/1/2.4 pips. No actual fills, costs, swaps, LC, or tick-level floating risk established. Train to Feb 1, validation to Apr 1, final Apr-May; selected per family using validation PF and >=100 train/validation trades. Same data previously used, not globally unseen.
Final test at 2.4 pips: validation-selected flow_start 361 trades PF .675, flow_CPER_M1M5 409 PF .723, flow_MA4 123 PF .713, flow_CPER_MA4 96 PF .654, CPER+MA4 only 598 PF .576. Across 555 final test configurations with >=100 trades, 0 reach PF 2 and 3 have PF>1 (post hoc; not validated). No deployable candidate.
## Experiment B: CPER baseline on 2020–2025 HistData USDJPY
Source https://www.histdata.com/download-free-forex-data/ and https://www.histdata.com/f-a-q/data-files-detailed-specification/ ; generic ASCII M1 Bid data in fixed EST without DST adjustment, converted by +5h to UTC. Obtained the six yearly ZIP files using the normal site's public form. SHA256s in coverage.csv. 2,180,211 observed M1 quotes after removal of all 720 duplicated-timestamp rows (120 per year). No fill or fabricated prices. 2023 has about 50k fewer observations than surrounding years; incomplete coverage, not verified continuous six years. See monthly_coverage.csv. CPER 5-bar high/low close-break on UTC M1/M5/M15/M30/H1/H4/D1 observed buckets; entry next observed open after opposite break, hold until reversal. No last unresolved position. Sparse buckets / weekend gaps are possible and not reconstructed. Hypothetical all-in 0/1/2.4 pips per completed trade, 0.01 lot, no actual spread, swap, leverage/LC or floating DD. At 2.4pips PF M1 .362, M5 .613, M15 .763, M30 .884, H1 .943, H4 1.084, D1 .977. H4 +21,197 JPY over 651 trades; two negative calendar years. Not an accepted scalping strategy.
Replay:
```sh
python -m pip install pandas numpy pyarrow numba
python histdata_acquire.py --symbols USDJPY --years "2020 2021 2022 2023 2024 2025"
python cper_histdata_baseline.py --out six_year_cper
python flow_exit_barriers.py --source parquet --data /path/to/alt_data --out half_year
```
Data source raw files not published here. Trade ledger transport: concatenated base64, decode and decompress:
```sh
base64 -d ledgers/half_year_selected.csv.gz.b64 > half_year_selected.csv.gz
cat ledgers/six_year_compact.csv.gz.b64.part* | base64 -d > six_year_compact.csv.gz
sha256sum half_year_selected.csv.gz six_year_compact.csv.gz
```
Expected SHA256 half-year 46d958a412a852845ede7846ea3e359f4daed61cfd2e626c0188f03b9b6069f4 ; compact six-year 99926bcf9437f0aacf8e3815492280c0df6cdf44c0f3e75251e8eae5cb665c3d. Compact ledger 212118 trades; timestamps in UTC epoch minutes, prices in thousandths of yen, gross_tenth_pip in tenths of a pip. Net yen at assumed 2.4 pips = gross_tenth_pip - 24 (0.01 standard lot). Raw complete trade logs reproduced by script. Closed DD is not floating DD. 
Six-year true two-sided cross-price test still not completed at time of baseline. Actual executed Bid/Ask costs still missing.
