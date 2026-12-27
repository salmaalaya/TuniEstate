<div align="center">

# 🏠 TuniEstate

**AI-powered real estate intelligence for the Tunisian market**

Price estimation with confidence intervals · 24-governorate price forecasting · Budget-based zone recommendations · Explainable AI · Tunisian legal knowledge graph

[![CI](https://github.com/salmaalaya/TuniEstate/actions/workflows/ci.yml/badge.svg)](https://github.com/salmaalaya/TuniEstate/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/SARIMA-statsmodels-4B8BBE)
![Neo4j](https://img.shields.io/badge/Neo4j-4581C3?logo=neo4j&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Integrated Project (PI-DS 4DS5) · ESPRIT School of Engineering × Value · 2025–2026*

<img src="docs/screenshots/index.png" alt="TuniEstate home page" width="900">

</div>

---

## Why TuniEstate?

Buying property in Tunisia means working with listings nobody has checked, no public
price history and legal rules that are hard to read. TuniEstate is a multi-agent
platform for **buyers, investors and real estate professionals**:

- 🔎 **Listing verification**: anomaly detection and a trust score for each property
- 📈 **Market forecasting**: price trends by governorate and emerging zones
- 💰 **Explainable valuation**: an AI price estimate with its uncertainty and the factors behind it
- 💡 **Investment advice**: BUY / HOLD / AVOID verdicts and the best zones for a given budget
- ⚖️ **Legal compliance**: checks against Tunisian law, with a 0–100 risk score
- 🗣️ **Multilingual**: French, English, Arabic and Tunisian Darija

> This repository contains the **market intelligence and valuation** layer together with the
> **legal knowledge graph** pipeline. The data pipeline and the other models are in the team
> repositories listed under [Related repositories](#related-repositories).

## Screenshots

| Market trends (SARIMA) | Price map |
|---|---|
| <img src="docs/screenshots/sarima.png" width="440"> | <img src="docs/screenshots/map.png" width="440"> |
| **Price estimation** | **Where to buy for my budget** |
| <img src="docs/screenshots/estimation.png" width="440"> | <img src="docs/screenshots/recommandations.png" width="440"> |
| **Explainability (XAI)** | **AI assistant** |
| <img src="docs/screenshots/xia.png" width="440"> | <img src="docs/screenshots/chatbot.png" width="440"> |

<details>
<summary>Platform dashboard and mobile views</summary>

<img src="docs/screenshots/dashboard.png" width="880">
<img src="docs/screenshots/mobile.png" width="880">
</details>

## Features in this repository

| Module | What it does | How |
|---|---|---|
| **Price estimation** | Estimates a price from city, surface, rooms and floor, with an 80 % interval, a confidence score and its price per m² compared with the city median | Random Forest (200 trees) on 8,673 sale listings. The interval comes from the spread between trees. |
| **Market trends** | Forecasts the price per m² up to 12 quarters ahead with a 95 % confidence band, for each of the 24 governorates | SARIMA(1,1,1)(1,1,0)₄ with an ADF stationarity test. Orders can be tuned from the UI. |
| **Price map** | Median price per m² and year-over-year growth for each governorate | Plotly geo bubble map |
| **Zone recommender** | Ranks neighbourhoods for a budget, a property type and priorities (price, investment, centre, safety, transport) | Zone profiles adjusted with live SARIMA prices and growth |
| **Explainability** | R², RMSE, sample size and the real feature importances of the model in production | Random Forest impurity importances, with one-hot columns grouped |
| **AI assistant** | Answers market questions using the latest analysis as context | OpenAI if `OPENAI_API_KEY` is set, rule-based demo mode otherwise |
| **Legal knowledge graph** | Turns the Tunisian *Code des droits réels* into 967 rules over 335 articles: who must, may or may not do what, and under which article | PDF → articles → rules with a local LLM (Mistral via Ollama) → validation → Neo4j. See [`legal/`](legal/README.md). |
| **Scrapers** | Collect listings from Mubawab and other portals | requests and BeautifulSoup, Selenium. See [`scraping/`](scraping/). |

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        S1[Mubawab · Tayara<br/>Tecnocasa · RE/MAX]
        S2[INS price index<br/>BCT rate · inflation<br/>BVMT stock market]
        S3[Code des droits réels<br/>PDF]
    end
    subgraph Data
        D1[(listings_clean.csv<br/>22k listings)]
        D2[(governorate panel<br/>24 gov × 44 quarters)]
        D3[(Neo4j legal graph)]
    end
    subgraph "FastAPI backend"
        M1[Random Forest<br/>price estimator]
        M2[SARIMA<br/>forecaster]
        M3[Zone<br/>recommender]
        M4[Assistant]
    end
    UI[Web frontend<br/>HTML · CSS · Plotly]

    S1 -->|scraping/| D1
    S2 --> D2
    S3 -->|legal/ + Mistral| D3
    D1 --> M1
    D2 --> M2 --> M3
    M1 & M2 & M3 & M4 -->|REST /api| UI
```

## Challenges and solutions

| Challenge | Solution |
|---|---|
| 6,877 real listings with no clean labels | Unsupervised anomaly detection, explained with SHAP |
| No public historical price series | A composite index built from the INS price index, construction costs and stock-market signals (see [`data/README.md`](data/README.md)) |
| Making recommendations trustworthy | Scoring, CAGR projection and reinforcement learning combined into one decision |
| The legal AI cited foreign law | Every extracted rule is tied by code to the article it came from, the prompt is restricted to Tunisian law, and a test fails if any foreign law appears (see [`legal/README.md`](legal/README.md)) |
| Tunisian Darija in NLP | A hand-built normalisation dictionary of 140+ dialect terms |

## Quick start

```bash
git clone https://github.com/salmaalaya/TuniEstate.git
cd TuniEstate
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.backend.api.main:app --reload
```

Open **http://localhost:8000**. The API documentation is at **http://localhost:8000/docs**.
You can also run `./run.sh` (macOS/Linux) or `run.bat` (Windows).

The price model trains in the background at startup; the pages work right away and estimation is available a few seconds later. To use the full AI
assistant, copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

**Docker**

```bash
docker build -t tuniestate .
docker run -p 8000:8000 --env-file .env tuniestate
```

A `render.yaml` file is included for one-click deployment on [Render](https://render.com).

**Tests**

```bash
pip install pytest
pytest            # 26 end-to-end tests: every endpoint, every page, the legal data
```

GitHub Actions runs the tests on Python 3.11, 3.12 and 3.13 for every push.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/status` | Readiness, governorates, cities, model metrics |
| `GET` | `/api/metrics` | R², RMSE, sample size, feature importances |
| `GET` | `/api/dataset` | Training sample: listings per source, most represented cities |
| `POST` | `/api/train` | SARIMA forecast: `{"gouvernorat": "Sousse", "horizon": 6}` |
| `GET` | `/api/map-data` | Median price and YoY growth for each governorate |
| `POST` | `/api/estimate` | `{"city": "La Marsa", "surface": 120, "bedrooms": 3, "bathrooms": 2}` |
| `POST` | `/api/recommend` | `{"budget": 300000, "ville": "Sousse", "priorities": ["investissement"]}` |
| `GET` | `/api/search` | `?city=Sousse&max_price=300000` |
| `POST` | `/api/chat` | `{"message": "Est-ce le bon moment pour acheter ?"}` |

## Model performance

Measured on a 20 % hold-out set (1,735 listings):

| Model | Metric | Value |
|---|---|---|
| Random Forest price estimator | R² | 0.40 |
| | RMSE | ≈ 252,000 TND |
| | Top features | surface (49 %), GPS location (29 %), bathrooms (10 %) |
| SARIMA, Sousse example | AIC | 317 |
| | 6-quarter forecast | +9.8 % |

> **Limitations.** The R² is modest. Asking prices on classified sites are noisy:
> duplicates, missing fields, prices typed per m² instead of in total. The model also has no
> features yet for property type, condition or amenities (equipment and floor are fixed
> placeholders). The offline pipeline in [`ml/`](ml/README.md) adds features parsed from the
> listing text and reaches **R² 0.71** on Mubawab listings. Bringing those features and the
> data pipeline's anomaly filter into the app is the main next step. Historical governorate prices are estimates, so
> read the forecasts as trends.

## Project structure

```
TuniEstate/
├── app/
│   ├── backend/
│   │   ├── api/main.py            # FastAPI app: REST API + serves the frontend
│   │   └── core/
│   │       ├── price_estimator.py # Random Forest + confidence intervals
│   │       ├── sarima_engine.py   # SARIMA forecasting per governorate
│   │       └── recommender.py     # budget → zone ranking
│   └── frontend/                  # 8 pages, design system in css/style.css
├── data/                          # anonymised listings + governorate panel (see data/README.md)
├── legal/                         # PDF → rules → Neo4j legal knowledge graph
├── ml/                           # offline research pipeline (R² 0.71 on Mubawab, see ml/README.md)
├── desktop/                       # Tkinter desktop client (first prototype)
├── scraping/                      # listing scrapers
├── scripts/prepare_listings.py    # builds data/listings_clean.csv from the raw export
├── docs/                          # screenshots and figures
├── tests/                         # pytest suite (API, pages, legal data)
├── .github/workflows/ci.yml       # CI on Python 3.11–3.13
├── Dockerfile · render.yaml · requirements.txt · .env.example · LICENSE
```

## Team

Built by a team of six data science students at **ESPRIT School of Engineering**, with **Value**:

| | |
|---|---|
| **Salma Alaya** | [LinkedIn](https://tn.linkedin.com/in/alaya-salma-a2470b225) |
| **Manar Zaghouani** | [LinkedIn](https://tn.linkedin.com/in/manar-zaghouani-859994298) |
| **Wissem Bahar** | [LinkedIn](https://es.linkedin.com/in/wissem-bahar-b8163a203) |
| **Wissal Bahar** | [LinkedIn](https://tn.linkedin.com/in/wissalbahar) |
| **Yosr Ben Mahmoud** | [LinkedIn](https://tn.linkedin.com/in/yosr-ben-mahmoud-846043230) |
| **Nourhen Mraieh** | [LinkedIn](https://tn.linkedin.com/in/nourhenmraieh) |

Supervised by **Wiem Zaouga** ([LinkedIn](https://tn.linkedin.com/in/wiem-zaouga-3354b5250)).

## Related repositories

- [EstateMind: team repository](https://github.com/manarzh1/Esprit-PIDS-4DS5-2026-EstateMind)
- [Data pipeline](https://github.com/manarzh1/Esprit-PI-DS-4DS5-2026-EstateMind-DataPipeline): scraping, cleaning, PostgreSQL
- [Models (ML & DL)](https://github.com/manarzh1/Esprit-PI-DS-4DS5-2026-EstateMind-Models): price prediction, anomaly detection, XAI

## Data and ethics

Listings were collected from public pages for academic research only. The published
dataset contains no titles, descriptions, URLs or contact details, and coordinates are
rounded. If you are a rights holder and want data removed, please open an issue.

## License

[MIT](LICENSE) © 2026 The TuniEstate team. The listing data was collected for academic
research; see [Data and ethics](#data-and-ethics).
