# Data provenance

The canonical panel `global_equity.csv` contains daily price observations for the 16 market labels listed in `config.py`. The configured sample period is 2003-01-01 to 2025-12-31; after trading-day alignment, the checked-in panel covers 2003-01-06 to 2025-12-30.

The primary data source is Yahoo Finance. Run the following from the repository root to reconstruct the panel:

```bash
python src/fetch_market_data.py
```

The script reads the ticker-to-label mapping from `config.py`, retrieves the available daily close/adjusted-close series, aligns the market calendars, removes excessively sparse columns, and writes `data/global_equity.csv`. The downloaded data are third-party data and remain subject to Yahoo Finance terms of use.

The checked-in CSV is a processed replication cache for the reference results. It is not an official Yahoo Finance data release. If redistribution of the processed cache is not permitted for a particular use, remove the CSV before publishing and distribute the downloader, ticker list, date range, cleaning rules, and a checksum of the local replication file instead.

`vix.csv` is an auxiliary VIX series. It is retained for data provenance and optional crisis-state checks; it does not enter the main 16-market Diebold--Yilmaz network calculation.
