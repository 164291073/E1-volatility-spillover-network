# Dynamic Equity-Market Connectedness and ABM--HAR Forecasting

This repository contains the code and replication materials for the study of dynamic connectedness among global equity markets using the Diebold--Yilmaz generalized forecast-error variance decomposition, a network-driven agent-based model (ABM), and a heterogeneous autoregressive (HAR) benchmark.

The repository is organized so that the reported results can be regenerated from the processed price panel or from the public data source described below.

## Data source

The canonical replication sample contains daily price observations for 16 equity-market indices. The target period specified in `config.py` is 1 January 2003 to 31 December 2025; after trading-day alignment, the checked-in panel spans 6 January 2003 to 30 December 2025 and contains 3822 observations.

The market labels are:

`US_SPX`, `US_NDX`, `US_DJI`, `DE_DAX`, `UK_FTSE`, `FR_CAC`, `NL_AEX`, `JP_N225`, `KR_KOSPI`, `HK_HSI`, `CN_SSE`, `TW_TAIEX`, `AU_ASX`, `BR_BOV`, `MX_MXX`, and `IN_BSE`.

The primary download script is `src/fetch_market_data.py`. It retrieves the configured Yahoo Finance ticker series through the Yahoo Finance chart endpoint, uses the available daily close/adjusted-close field, aligns the trading calendars, removes columns whose missing rate exceeds the configured threshold, and writes `data/global_equity.csv`. The ticker-to-label mapping and date range are defined in `config.py`.

`data/global_equity.csv` is included as a processed cache so that the reference results can be reproduced without making an external request. `data/vix.csv` is an auxiliary VIX series and is not an input to the main DY network. Third-party market data are subject to the data provider's terms of use; users who redistribute this repository should verify the applicable terms and may instead redistribute only the download script and ticker/date specification.

## Repository layout

```text
config.py                    # sample, ticker, model, and forecast settings
requirements.txt             # core Python dependencies
data/global_equity.csv       # processed 16-market replication panel
data/vix.csv                 # auxiliary VIX series
data/README.md               # data provenance and reconstruction notes
src/01_load_data.py          # data loading and transformations
src/02_volatility.py         # returns, squared returns, EWMA, and GARCH
src/03_spillover.py          # VAR and Diebold--Yilmaz FEVD/network metrics
src/04_network_viz.py        # figures
src/05_abm_forecast.py       # ABM, HAR, forecast combination, and evaluation
src/06_calibrate.py          # calibration utilities
src/fetch_market_data.py     # Yahoo Finance data downloader
src/_bootstrap.py            # import/path helper
src/run_all.py               # complete pipeline
output/                      # reference tables and figures
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduction commands

Run the numerical self-tests first:

```bash
python src/run_all.py --selftest
```

Run the complete pipeline using the checked-in data cache:

```bash
python src/run_all.py
```

To regenerate the price panel from Yahoo Finance before running the pipeline:

```bash
python src/fetch_market_data.py
python src/run_all.py --selftest
python src/run_all.py
```

For a faster network-only run that skips the ABM forecast layer:

```bash
python src/run_all.py --skip-abm
```

The pipeline writes CSV tables to `output/` and figures to `output/figures/`. Synthetic data are used only as a fallback for self-tests; synthetic-data output must not be used as empirical results.

## Main reference outputs

- `output/table1_spillover_matrix.csv`: full-sample normalized FEVD matrix;
- `output/table2_net_spillover.csv`: market-level FROM, TO, and NET measures;
- `output/table_network_metrics.csv`: network metrics at the main threshold;
- `output/table_network_robustness.csv`: threshold sensitivity results;
- `output/rolling_spillover.csv`: rolling total and directional connectedness;
- `output/oos_forecasts.csv`: out-of-sample forecasts by origin and horizon;
- `output/table3_forecast_eval.csv`: MAE, RMSE, bias, interval coverage, and AUC diagnostics;
- `output/figures/`: paper figures in PNG and PDF formats.

## Interpretation note

The main specification uses returns and therefore measures statistical return connectedness rather than a structural causal measure of volatility transmission. Squared returns, EWMA, and GARCH inputs are used as robustness checks. A positive NET value identifies a statistical net transmitter in the forecast-error variance network; it should not be interpreted as proof of a causal source of risk. The ABM--HAR blend is evaluated as a complementary mechanism and forecasting system and is not assumed to dominate HAR at every horizon.

## Citation and versioning

Before publication, create a tagged GitHub Release so that the exact code version used in the paper can be identified. Replace the repository placeholder in the manuscript's Data Availability statement with the final public GitHub link and release tag.
