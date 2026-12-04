# CSI500 Stock Selection with Gradient-Boosted Ensembles

**Jinglin Xiao · Machine Learning Course Project · Spring 2026**

A stock-selection pipeline that combines LightGBM and XGBoost predictions through cross-sectional ranking. The project explores technical signals, recency-weighted training, and constrained portfolio construction for the CSI500 universe.

Built on the [NYUSH-ML competition starter repository](https://github.com/NYUSH-ML/ml-competition-sp26). This repository preserves the coursework implementations; it is a research project, not a production trading system.

## Approach

1. Build 14 technical features from daily prices, volume, and turnover.
2. Train a LightGBM regressor with Huber loss and an XGBoost regressor, using early stopping and higher weights for recent observations.
3. Convert each model's predictions into daily cross-sectional percentile ranks and average the two ranks.
4. Select the top 30 stocks by default and assign weights proportional to descending rank.
5. Compare with an XGBoost reference model using rank information coefficient (IC) and forward-return diagnostics.

| Component | Implementation |
| --- | --- |
| Momentum | 1-, 5-, 10-, 20-, and 60-observation returns |
| Risk and activity | 20-observation volatility, volume z-score, average turnover |
| Price position | Close relative to 20/60-observation moving averages; RSI-14 |
| Cross-sectional features | Percentile ranks of 5/20-observation returns and volatility |
| Target | Forward return over **10 stock observations** in the supplied code |
| Ensemble | Equal-weight average of LightGBM and XGBoost percentile ranks |
| Portfolio | At least 30 names, long-only, fully invested, at most 10% per name |
| Second submission | Cross-sectionally median-centered target; excludes zero-volume stocks on the prediction date |

**Implementation status:** the target column retains the historical name `target_5d`, but `FORWARD_HORIZON = 10`. The evaluation code also contains horizon and split inconsistencies. Read [methodology notes](docs/methodology.md) before interpreting results. No verified performance numbers or live competition rankings were supplied with this source snapshot.

## Repository guide

| Path | Purpose |
| --- | --- |
| `Model_building.py` | Main historical evaluation: walk-forward validation, held-out test, and XGBoost comparison |
| `Jinglin_Model_submission1.py` | First portfolio-generation implementation |
| `Jinglin_model_submission2.py` | Second portfolio-generation implementation |
| `Jinglin_Model_modify.py` | Alternative experimental workflow that also generates a portfolio |
| `features.py` | Shared technical features and forward-return target |
| `download_data.py` | Course utility for downloading data via AKShare |
| `validate_submission.py` | Course utility for portfolio constraint checks |
| `score_submission.py` | Course utility for realized returns over a specified window |
| `docs/` | Methodology, provenance, original course instructions, and publishing notes |

The original script names are retained so existing references remain usable. Run commands from the repository root.

## Setup

Python 3.10 or newer is required by the source syntax. A Python 3.11 virtual environment is a reasonable starting point for the declared NumPy 1.x dependency range.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. Dependencies specify ranges, not a frozen historical environment; exact historical numerical reproduction is not guaranteed.

## Data

Place these files in `data/`, or generate them with the provided downloader:

- `constituents.csv`: `stock_code`, `stock_name`, `as_of_date`.
- `prices.parquet`: dated stock OHLCV bars, including turnover for this feature set.
- `index.parquet`: dated CSI500 benchmark bars.

```bash
python download_data.py --start 20250101 --end 20260421
```

The downloader uses a current constituent list and forward-adjusted prices. A download today is not the original point-in-time competition snapshot. The clean upload package excludes market data and generated portfolios. Preserve your original data separately for historical reproduction.

## Run the historical evaluation

```bash
python Model_building.py
# Faster diagnostic run without walk-forward CV:
python Model_building.py --skip-cv
```

The evaluation script applies an April 21, 2026 feature-date cutoff. It prints rank IC and return diagnostics to the terminal. Its return output is mislabeled as daily: it averages overlapping forward-horizon returns. The current benchmark comparison is not horizon-matched; these outputs must not be presented as validated excess returns.

## Generate and validate portfolios

Use a data snapshot containing the relevant prediction date. These commands select explicit historical dates rather than silently using the latest cached date:

```bash
python Jinglin_Model_submission1.py --as-of 20260430 --out submissions/week1.csv
python validate_submission.py submissions/week1.csv

python Jinglin_model_submission2.py --as-of 20260508 --out submissions/week2.csv
python validate_submission.py submissions/week2.csv
```

If needed, update the local snapshot first with `python download_data.py --update --end 20260510`. This changes local data; preserve the original snapshot before doing so. The submission scripts expose inherited CV switches but do not run CV.

For realized-return scoring, the local data must also cover the evaluation window and its entry price:

```bash
python score_submission.py submissions/week2.csv --start 20260511 --end 20260515
```

Scoring is separate from the historical evaluation diagnostics. Validate against an existing `data/constituents.csv`: the validator skips universe membership checks when that file is missing.

## Reproducibility and attribution

- The supplied files do not include the original submitted portfolios, final report, or recorded scores.
- The original reproduction note reports that submission 1 lacked a fixed seed in one component. The current submission scripts use seed `114514`; historical weights cannot be claimed to reproduce exactly.
- The evaluation scripts still have XGBoost components without explicit seeds. Dataset revisions, package versions, and parallel execution can also affect reproduction.
- Course starter code and personal extensions are distinguished in [provenance](docs/provenance.md).
- The original [competition instructions](docs/competition-original.md) and [reproduction note](docs/reproduction-original.md) are preserved for context; their commands and claims may be stale.

See [publishing notes](docs/publishing.md) for uploading this project to a personal repository.
