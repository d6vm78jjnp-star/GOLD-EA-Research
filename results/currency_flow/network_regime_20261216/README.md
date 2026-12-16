# CPER True USDJPY — ATR正規化／27エッジ通貨ネットワーク／強弱失速・局所学習
2026-12-16。実価格OHLCVの**予備検証**。正式6年合格ではない。実取引なし。

## データ／再現
以前取得済みの [Yllvar/fx-historical-data](https://huggingface.co/datasets/Yllvar/fx-historical-data) revision 4e694887c7f63d7e2c15a66aeebc4f45450cb381（データセット側表記 CC BY 4.0、Dukascopy由来ForexSB OHLCV）から主要28ペア＋XAUUSDを使用。各200,000本、計5,800,000本。前回 lead_residual_20261216 の29ファイルSHA256と全て一致。USDJPY 2025-11-12 07:11 UTC〜2026-05-28 09:59 UTC、他ペア期間は coverage.csv。OHLC/時刻一意性を確認。独立したBid/Ask、quote side、ティック実行価格は未確認。Volumeは使用せず、実出来高と主張しない。

Dukascopy直接のUSDJPY 2025-01-02 ASK M1取得はHTTP 503。今回新規Bid/Ask取得なし。未取得分の合成・補完無し。生データは重複保存しない。再現:
```sh
python -m pip install numpy pandas pyarrow scikit-learn
python results/currency_flow/two_sided_20261216/download.py
python results/currency_flow/lead_residual_20261216/download_extra.py
D=results/currency_flow/network_regime_20261216
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$D/study.py" --data alt_data --out "$D"
python "$D/event_study.py" --data alt_data --out "$D"
python "$D/audit.py" --out "$D"
```
Use coverage.csv to verify downloaded SHA256. Source revision pinned in download scripts.

## Method
- Exact UTC M1 grid, no filled prices; rolling returns require consecutive valid candles; ATR = preceding 60 consecutive log true ranges (shift one bar). Signal at minute close, entry next scheduled minute open, cancel if no open. Exit at scheduled holding horizon or next available observed open if missing; delayed exits can span weekends and are reported in execution_audit.csv. Signals near phase boundaries with incomplete outcomes excluded (censoring risk). Entry delay stress +1 minute, not seconds/ticks.
- Nested 3/4/5/6 shared currencies (EUR, GBP, AUD, NZD, CHF, CAD fixed order); both USD and JPY signs separately match breadth 50%, 2/3, 5/6, 100%. ATR-normalized returns at 1/3/5/10/15/30/60 minutes; acceleration, deceleration, fade with/without M1 CPER. A 27-edge graph excludes USDJPY. Weighted least squares on signed log returns, inverse training median ATR weights, pseudo-inverse with rank 7. Strong opposite USD/JPY graph signs plus acceleration/fade. This graph estimates prices, not actual order flows. ATR weighting is not full covariance adjustment. Common currency triangles are redundant: report concurrent and strictly subsequent return correlations separately.
- Ridge local models fit train only, features from 1/5/15/60-minute graph strengths, normalized breadth/dispersion, acceleration and GOLD, plus separate target-only CPER/returns control and combined variant. 6 horizons, two ridge alphas, three train prediction quantiles. Train before 2026-02-01, validation Feb–Mar, test 2026-04-01 onward. Select best validation PF (cost 2.4 pips) per family with >=100 train and validation trades. Test not used for this selection, but dates overlap prior experiments; not globally unseen. No walk-forward in this study.
- One position/model, no averaging. USDJPY standard 0.01 lot = 1,000 USD, 10 JPY/pip. Initial 1,000,000 JPY conceptually, evaluate additive PnL; assumed round-trip 0/1/2.4 pips including spread + commission (NOT verified XM costs). No actual margin, swaps, slippage, tick path or LC simulation. Closed-equity DD isn't floating DD. Observed M1 adverse extreme is a proxy only and can miss gaps. Event paths at 1/3/5/10/15/30m on selected entry cohort, excluding gaps/boundaries; descriptive, not selection.
- CPER baseline on 1/5/15/30/60/240/1440m completed UTC observed-price buckets, reverse on 5-bar high/low close break, next available observed open; missing bucket not synthesized, but sparse buckets may contain missing M1 and baseline can hold over gaps. Baseline phase attribution by entry, including position outcomes that cross cut; baseline is descriptive, not training input.
- Price strength uses no USDJPY input for network/breadth; CPER filter and target control explicitly separate. Correlations use overlapping observations (not independent trades). Model grid counts configurations x holds, not number of trades. No TP/SL optimization, SMC, AVWAP, full covariance correction, 6-year or LC verification here.

## 新規実測結果
3,048 model/hold combinations × 3 phases × 3 cost scenarios. 10 chosen families, 32,599 trade records including +1min stress (not independent across models). No tested final-phase case with >=100 trades and PF>=2 at 2.4pips. All validation-selected families lose money in final phase. Highest selected PF was ATR fade (1m, six currencies, unanimous, CPER off, 30m holding): 48 test trades, PF 0.701, win 60.42%, -1,302 JPY, closed DD 2,404 JPY; low sample. Ridge combined: 179 test trades, PF 0.609, -4,170 JPY; cost-free PF only 1.015; +1min delay PF 0.589. Cross-only ridge: 158 trades PF 0.585. Network acceleration with CPER: 1,117 trades PF 0.499, -24,687 JPY. In 5m lookback test: same-window triangle correlation 0.99777 vs next 5m 0.04268 (overlapping samples); graph 0.99845 vs next 5m 0.02821. No reliable actionable leading edge here. Post-hoc strongest final case >=100 trades: PF 1.031 (174 trades, +214 JPY); not independently validated, cannot promote.
CPER-only 2.4-pip all-period PF M1 .366 (14,701 trades), M5 .520 (2,923), M15 .650 (945), M30 .674 (484), H1 .877 (233), H4 .736 (53), D1 .169 (12). No time frame profitable. Not six years. 
Selected and CPER trade logs independently assert timestamps and PnL. Observed adverse and closed-equity metrics in CSV do not constitute LC or real floating drawdown proof. Target PF 2, 7,800 trades, 5m JPY profit, 500k JPY max combined negative floating loss, LC0, six years: not formally verified/achieved. No EA completion claim.
