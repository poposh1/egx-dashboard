# EGX Quantitative Ranking Dashboard

A machine-learning pipeline and dashboard that ranks 65 Egyptian Exchange (EGX) stocks every trading day and shows why each stock got its rank.

Built by team IONMONKS for the DEPI graduation project (December 2026).

**This is an educational project. It is not investment advice.**

Live app: _add the Streamlit Community Cloud link here once it is deployed._

## What it does

1. Downloads daily prices (Yahoo Finance), the USD/EGP rate, Brent oil and news volume and tone (GDELT).
2. Builds 33 features that can be compared across stocks and days (cross-sectional ranks, returns, RSI, volatility, macro interactions, a market-regime filter).
3. Scores each stock with a 60% CatBoost + 40% XGBoost ensemble trained on a 10-day trend target, using the latest 750 trading days. The model is retrained when it is more than 40 days behind the data.
4. Ranks the stocks, rates them from Very Strong to Very Weak, and calculates how much each factor contributed to each score.
5. Shows everything in a Streamlit dashboard: ranking page, a page per stock (price chart, indicators, rank history), a "Why this score" tab and a "Track record" tab.

A GitHub Actions workflow runs the whole chain Sunday to Thursday at 14:00 UTC and commits the refreshed files in `data/`.

## How good is it?

Short answer: the ranking carries a small signal, and it does not beat buy-and-hold after realistic trading costs.

- The model is tested on days it did not train on. The project report and the final presentation quote the hold-out test from 30 Nov 2025 to 9 Nov 2026 (65 stocks, 14,888 rows): ROC-AUC 0.5365, rank IC 0.078, top 10 ranked stocks +2.16% over 10 days, bottom 10 +0.28%, market +1.47%.
- The pipeline scores the stocks every day with the saved model, and retrains it only when it is more than 40 days behind the data (or the features or prices change). The numbers in `data/model_report.json` and on the dashboard come from the latest retrain, so they can differ from the report. Quote what is on screen on the day.
- A separate walk-forward test (six periods, trading costs included) showed the edge is gone after realistic costs.

## News data

The news inputs are two market-wide numbers per day (volume and tone), not text for each stock. When GDELT limits requests, the pipeline carries the last known values forward, records it in `data/update_status.json`, and the dashboard shows a banner.

## Run it yourself

Dashboard only:

```
pip install -r requirements.txt
streamlit run app.py
```

Daily update and model (needs internet; this is what GitHub Actions runs):

```
pip install -r requirements-pipeline.txt
python scripts/run_daily.py
```

On Windows you can also double-click `open_dashboard.bat`.

## Folder map

| Path | What it is |
|---|---|
| `app.py`, `dashboard_data.py` | The Streamlit dashboard. It only reads files from `data/`. |
| `scripts/update_data.py` | Downloads prices, USD/EGP, Brent oil and news. |
| `scripts/features.py` | Builds the 33 features. |
| `scripts/train_and_predict.py` | Trains the ensemble, writes predictions and the test evaluation. |
| `scripts/explain.py` | Factor contributions behind each score. |
| `scripts/run_daily.py` | Runs the three steps in order. |
| `.github/workflows/daily_update.yml` | The daily GitHub Actions job. |
| `data/` | Datasets, predictions, history, model report and status files. |
| `CHANGES.md` | Notes on recent changes (news fix and the "carried forward" warning). |

## Limitations

- The signal is small and is not enough to pay for trading costs.
- It ranks stocks against each other. It does not forecast a price.
- The costs in the walk-forward test are flat assumptions, and the system has not been paper-traded.
- All test periods are inside a rising market in one country.
- Data comes from Yahoo Finance and GDELT, which can be late or incomplete. Stocks with no recent trading volume are left out of the ranking.

## Credits

Prices from Yahoo Finance. News from the GDELT Project. Built by team IONMONKS for the DEPI program, 2026.
