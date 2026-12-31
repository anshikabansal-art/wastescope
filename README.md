# WasteScope

**Can we tell, one month ahead, which Bengaluru wards will see a surge in garbage complaints?**

WasteScope is a final-year B.Tech project at CHRIST (Deemed to be University), Bengaluru. It combines a machine-learning forecast, a strict evaluation, a FastAPI + PostGIS backend and a React dashboard, built on 326,156 public municipal grievances across the city's 198 legacy BBMP wards.

## What we found

The honest answer: **partly, but a simple rule does just as well.**

| Test | XGBoost model | Expected by chance | Simple momentum rule |
|---|---|---|---|
| 12-month rolling backtest (exploratory) | 195 surges caught | 132.8 | 205 |
| Locked test, Oct-Nov 2024 (42 surges) | 13 surges caught | about 10.6 | see report |

- In the backtest the model caught 1.47 times as many surges as chance (95% CI 1.31 to 1.63). Some of those months overlap the development period, so this is not an independent test.
- On the locked test the model could not be told apart from chance (permutation p = 0.25 for the hit count).
- The momentum rule, which compares this month's complaints with the recent average, matched or beat the model. An advantage for machine learning is **not demonstrated** on this data.

![Surges caught by the model and the baselines](docs/figures/fig3_pooled_tp_vs_baselines.png)

Full details: [rolling-origin report](backend/validation/rolling_origin/rolling_origin_report.md)

## How we tested it

- **No peeking at the future:** each month is predicted using only earlier months.
- **Locked test:** two months were held back and scored with a frozen model.
- **Fair comparisons:** persistence, momentum and chance baselines, all given the same number of flags.
- **Uncertainty:** ward-cluster bootstrap intervals and within-month permutation tests.
- **Written rule for success:** the reading rule was fixed before the backtest was run.

## What is in the system

- **Forecast:** XGBoost on ward-month features, with SHAP explanations. A graph neural network was also tried as a comparison.
- **API:** FastAPI with PostgreSQL/PostGIS. Endpoints cover ward risk, history, explanations, 12-month profiles, spatial clusters and population-adjusted rankings.
- **Dashboard:** React, TypeScript, Tailwind CSS and MapLibre.
- **Email alert prototype:** off by default. It needs human approval, only sends to an allowlist, blocks government addresses and keeps an audit log.
- **Litter photo check:** a supplementary YOLOv8 detector with a rule-based review step. It is experimental, and its accuracy is low (mAP50 about 0.18).
- **Tests:** 78 test functions in `backend/tests`.

## Repository layout

```
backend/app/           API, services and data scripts
backend/alembic/       database migrations
backend/tests/         automated tests
backend/data/          ward-level aggregate tables and saved results
backend/validation/    evaluation code and reports
frontend/              React dashboard
docs/                  alert system notes, stability checks and figures
```

## Running it

This repository holds the code, ward-level tables and results. The database dump, trained model weights, map files and image datasets are **not included**, because of their size or because their licences are unverified. The full app and most tests need them, so they will not run from this repository alone.

To look through the evaluation, start with `backend/validation/rolling_origin/`.

With the database and model files in place:

```bash
cp backend/.env.example backend/.env
docker compose up -d --build
docker compose exec api pytest tests/ -v
```

The dashboard then opens at http://localhost:5173 and the API docs at http://localhost:8000/docs. The database password in `docker-compose.yml` is a default for local use only.

## Known limits

- The target is a **complaint** surge, which is not the same as actual waste on the street. It also reflects how often people report.
- The locked test is small: 42 surges in 396 ward-months.
- Festivals, bin overflow and missed collections were not evaluated.
- The population density feature disagrees strongly with the 2011 Census.
- More are listed in [known_gaps.json](backend/validation/known_gaps.json).

## Data and privacy

- Complaint counts come from public BBMP citizen grievances (`Vonter/bbmp-citizen-grievances`, ODbL 1.0; some content is BBMP copyright).
- Only ward-level monthly totals are published here. No complaint text, names, phone numbers or email addresses of citizens or staff are included.

## Team

- Anshika Bansal
- Aditya Francis Masih

Supervised by two faculty guides at CHRIST (Deemed to be University).

AI coding assistants were used while developing the software and analysis code.

## Licence

No licence has been chosen yet, so all rights are reserved by the authors.
