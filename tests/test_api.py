"""End-to-end tests of the TuniEstate API, run against the real datasets in data/."""
import time

import pytest
from fastapi.testclient import TestClient

from app.backend.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan: loads SARIMA data, starts model training
        deadline = time.time() + 180
        while not c.get("/api/status").json()["ml_ready"]:
            assert time.time() < deadline, "price model did not finish training"
            time.sleep(1)
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_status_lists_all_governorates(client):
    s = client.get("/api/status").json()
    assert s["sarima_ready"] and s["ml_ready"]
    assert len(s["gouvernorats"]) == 24
    assert "Tunis" in s["gouvernorats"] and "La Marsa" in s["cities"]
    assert "Inconnu" not in s["cities"]


def test_metrics_are_real_and_consistent(client):
    m = client.get("/api/metrics").json()
    assert 0 < m["r2"] < 1 and m["rmse"] > 0
    assert m["n_samples"] > 5000
    fi = m["feature_importance"]
    assert {"surface", "city"} <= set(fi)
    assert sum(fi.values()) == pytest.approx(1, abs=0.01)


def test_dataset_summary_adds_up(client):
    d = client.get("/api/dataset").json()
    assert sum(s["count"] for s in d["sources"]) == d["n_samples"]
    counts = [c["count"] for c in d["top_cities"]]
    assert "Inconnu" not in [c["name"] for c in d["top_cities"]]
    assert counts == sorted(counts, reverse=True)


def test_sarima_forecast_starts_after_last_observation(client):
    r = client.post("/api/train", json={"gouvernorat": "Sousse", "horizon": 6}).json()["data"]
    assert len(r["prevision"]["valeurs"]) == 6
    assert r["prevision"]["dates"][0] > r["historique"]["dates"][-1]
    for lo, v, hi in zip(r["prevision"]["lower"], r["prevision"]["valeurs"], r["prevision"]["upper"]):
        assert lo <= v <= hi
    assert client.get("/api/analysis").json()["data"]["gouvernorat"] == "Sousse"


def test_sarima_unknown_governorate_is_a_client_error(client):
    assert client.post("/api/train", json={"gouvernorat": "Atlantis"}).status_code == 400


def test_map_data_covers_every_governorate(client):
    data = client.get("/api/map-data").json()["data"]
    assert len(data) == 24 and all(d["prix_median"] > 0 for d in data)


def test_estimate_has_interval_and_like_for_like_market_delta(client):
    body = {"city": "La Marsa", "surface": 120, "bedrooms": 3, "bathrooms": 2, "budget": 500000}
    e = client.post("/api/estimate", json=body).json()["estimation"]
    assert e["ci_lower"] < e["predicted"] < e["ci_upper"]
    assert 0 <= e["confidence"] <= 100
    expected = (e["price_per_m2"] - e["city_ppm2"]) / e["city_ppm2"] * 100
    assert e["market_delta_pct"] == pytest.approx(expected, abs=0.6)


def test_bigger_surface_costs_more(client):
    small = client.post("/api/estimate", json={"city": "Tunis", "surface": 60}).json()["estimation"]
    big = client.post("/api/estimate", json={"city": "Tunis", "surface": 250}).json()["estimation"]
    assert big["predicted"] > small["predicted"]


def test_recommendations_penalise_out_of_budget_zones(client):
    budget = 300000
    r = client.post("/api/recommend", json={"budget": budget, "ville": "Tunis", "priorities": ["prix"]}).json()
    zones = r["zones"]
    assert [z["score"] for z in zones] == sorted((z["score"] for z in zones), reverse=True)
    assert any(z["price"] <= budget for z in zones), "fixture assumption: one Tunis zone is affordable"
    assert zones[0]["price"] <= budget, "the affordable zone must outrank pricier ones"


def test_search_respects_filters(client):
    res = client.get("/api/search", params={"city": "Sousse", "max_price": 300000}).json()["results"]
    assert res and all(x["city"] == "Sousse" and x["price"] <= 300000 for x in res)


def test_chat_demo_mode_without_key(client, monkeypatch):
    monkeypatch.setattr("app.backend.api.main.OPENAI_API_KEY", None)
    r = client.post("/api/chat", json={"message": "Quel est le prix au m² ?"}).json()
    assert r["mode"] == "demo" and "TND" in r["response"]


@pytest.mark.parametrize("page", ["/", "/index.html", "/sarima.html", "/estimation.html", "/recommandations.html",
                                  "/map.html", "/chatbot.html", "/xia.html", "/dashboard.html", "/css/style.css", "/js/api.js"])
def test_frontend_is_served(client, page):
    assert client.get(page).status_code == 200
