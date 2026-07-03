# Spark Energy Pipeline

A distributed ETL and forecasting pipeline for European electricity demand, built
on PySpark. It ingests hourly grid-load data for six countries, engineers
leakage-safe temporal features into a partitioned Parquet feature store, and
trains a gradient-boosted-tree model that forecasts load **41.8% more accurately
(MAE) than a strong seasonal-naive baseline**.

## Results

Evaluated on a strictly chronological 14-day hold-out (the most recent two weeks
of each country — no shuffling, no peeking at the future). 24,192 training rows /
2,016 test rows across six countries.

| Model | MAE (MW) | RMSE (MW) |
|---|---|---|
| Seasonal naive (previous week, same hour) | 1064.3 | 1671.9 |
| **Gradient-boosted trees (Spark MLlib)** | **619.7** | **850.1** |

**−41.8% MAE, −49.2% RMSE** over the naive baseline.

## What it does

- **Ingest** — reads raw hourly load, normalizes to UTC, drops implausible values,
  deduplicates by hour, and rebuilds a contiguous hourly grid per country so that
  missing hours survive as nulls (keeping lag/rolling features positionally correct).
- **Feature engineering** — positional lags (1h/24h/168h), trailing rolling
  mean/std (24h/168h, current row excluded to prevent leakage), calendar parts,
  and a within-country load z-score, with country metadata joined via broadcast.
- **Feature store** — writes Parquet partitioned by `country` and `year`.
- **Aggregation** — daily and ISO-weekly rollups, including daily peak load and the
  hour it occurred (argmax via `max(struct(...))`).
- **Forecasting** — a Spark MLlib `Pipeline`
  (`StringIndexer → OneHotEncoder → VectorAssembler → GBTRegressor`) scored against
  a seasonal-naive baseline on a chronological hold-out.

## Architecture

```mermaid
flowchart TD
    A[Raw hourly CSV] --> B[Ingest]
    B --> C[Feature engineering]
    C --> D[(Parquet feature store<br/>partitioned by country / year)]
    D --> E[Aggregate]
    E --> F[Daily / weekly rollups]
    D --> G[Forecast — GBT vs naive baseline]
```

## Data

The repository ships a **token-free sample slice** (`data/sample/`, six countries ×
2024-H1 hourly) so the full pipeline and forecast run out of the box. The source is
[ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) Actual Total Load.

## Quickstart

```bash
pip install -r requirements.txt

python -m pytest tests -v      # unit tests
python -m pipeline.run         # ingest → features → feature store → rollups
python -m pipeline.forecast    # trains the GBT, prints GBT vs naive metrics
```

No API token or cloud cluster required — everything runs locally on the committed
sample via a local[*] Spark session.

Fetching fresh data (optional)

To pull a different window directly from ENTSO-E, register for a free API token,
then:

```
cp .env.example .env          # add your ENTSOE_API_TOKEN
python -m scripts.fetch 2024-01-01 2024-07-01
```

The pipeline is source-agnostic — new data keys off the same schema, so no code
changes are needed.

Project layout

conf/        Spark session + canonical schema and country config
pipeline/    ingest · features · aggregate · run · forecast
scripts/     fetch (ENTSO-E)
tests/       unit tests for each stage
data/sample/ committed token-free slice

Tech stack

PySpark · Spark MLlib · Spark SQL window functions · Parquet · pytest · ENTSO-E API