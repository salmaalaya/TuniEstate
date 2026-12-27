"""
Price estimator — Random Forest regressor on scraped Tunisian listings.

Confidence intervals come from the spread of the individual tree predictions
(floored at half the test RMSE), so every estimate ships with an uncertainty band.
"""
import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[3] / "data"))
DATA_PATH = DATA_DIR / "listings_clean.csv"

NUMERIC = ["surface_m2", "bedrooms", "bathrooms", "latitude", "longitude",
           "equipment_score", "etage_num"]
CATEG = ["city"]

UNKNOWN_CITY = "Inconnu"  # listings without a city: kept for training, hidden from the UI

_model = None
_df_clean = None
_city_stats = None
_metrics = {"rmse": None, "r2": None, "n_samples": 0, "n_cities": 0}


def load_and_train():
    global _model, _df_clean, _city_stats, _metrics

    df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8")
    df = df[df["transaction_type"] == "vente"].copy()

    df["price"] = pd.to_numeric(df["price_value"], errors="coerce")
    df["surface_m2"] = pd.to_numeric(df["surface_m2"], errors="coerce")
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["equipment_score"] = 5.0
    df["etage_num"] = 2.0

    df = df.dropna(subset=["price", "surface_m2"])
    df = df[(df["price"] >= 47_000) & (df["price"] <= 4_500_000)]
    df = df[(df["surface_m2"] >= 20) & (df["surface_m2"] <= 800)]
    df["city"] = df["city"].fillna(UNKNOWN_CITY).str.strip().str.title()
    df["price_per_m2"] = df["price"] / df["surface_m2"]
    _df_clean = df

    _city_stats = (
        df.groupby("city").agg(
            median_price=("price", "median"),
            mean_price=("price", "mean"),
            min_price=("price", "min"),
            max_price=("price", "max"),
            count=("price", "count"),
            median_ppm2=("price_per_m2", "median"),
            lat=("latitude", "median"),
            lon=("longitude", "median"),
        ).reset_index()
    )
    _city_stats = _city_stats[_city_stats["count"] >= 3]

    X = df[NUMERIC + CATEG].copy()
    y = df["price"].copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Inconnu")),
        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, NUMERIC),
        ("cat", cat_pipe, CATEG),
    ])
    pipeline = Pipeline([
        ("prep", prep),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=4,
                                     n_jobs=-1, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    _model = pipeline
    _metrics["rmse"] = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    _metrics["r2"] = float(r2_score(y_test, y_pred))
    _metrics["n_samples"] = len(df)
    _metrics["n_cities"] = len(_city_stats)
    _metrics["feature_importance"] = _grouped_importance(pipeline)


def _grouped_importance(pipeline) -> dict:
    """Random Forest impurity importances, with one-hot city columns and lat/lon merged."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    imp = pipeline.named_steps["rf"].feature_importances_
    groups = {"city": "city", "surface_m2": "surface", "bedrooms": "bedrooms",
              "bathrooms": "bathrooms", "latitude": "gps", "longitude": "gps",
              "etage_num": "floor", "equipment_score": "equipment"}
    out: dict = {}
    for name, val in zip(names, imp):
        raw = name.split("__", 1)[1]
        key = "city" if raw.startswith("city_") else groups.get(raw, raw)
        out[key] = out.get(key, 0.0) + float(val)
    # constant placeholder features carry no signal; drop them from the report
    return {k: round(v, 4) for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v > 0.0005}


def is_ready() -> bool:
    return _model is not None


def get_cities() -> list:
    if _city_stats is None:
        return []
    return sorted(c for c in _city_stats["city"] if c != UNKNOWN_CITY)


def get_metrics() -> dict:
    return _metrics


def estimate(city: str, surface: float, bedrooms: float, bathrooms: float,
             budget: float = 0, etage: float = 2, equipment_score: float = 5) -> dict:
    if _model is None:
        raise RuntimeError("Modèle non initialisé")

    city_row = _city_stats[_city_stats["city"] == city]
    lat = float(city_row["lat"].values[0]) if len(city_row) else 36.8
    lon = float(city_row["lon"].values[0]) if len(city_row) else 10.18

    row = pd.DataFrame([{
        "surface_m2": surface,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "latitude": lat,
        "longitude": lon,
        "equipment_score": equipment_score,
        "etage_num": etage,
        "city": city,
    }])

    prep = _model.named_steps["prep"]
    rf = _model.named_steps["rf"]
    X_t = prep.transform(row)
    tree_preds = np.array([t.predict(X_t) for t in rf.estimators_]).flatten()
    predicted = float(tree_preds.mean())
    std = float(tree_preds.std())
    half_ci = max(1.28 * std, 0.5 * _metrics["rmse"])
    confidence = max(0, min(100, int((1 - std / predicted) * 100))) if predicted > 0 else 0

    city_median = float(city_row["median_price"].values[0]) if len(city_row) else None
    city_ppm2 = float(city_row["median_ppm2"].values[0]) if len(city_row) else None
    city_min = float(city_row["min_price"].values[0]) if len(city_row) else None
    city_max = float(city_row["max_price"].values[0]) if len(city_row) else None
    # Compare like with like: price per m² of this property vs the city median price per m².
    ppm2 = predicted / surface if surface > 0 else None
    market_delta_pct = ((ppm2 - city_ppm2) / city_ppm2) if (ppm2 and city_ppm2) else None

    # Surface possible avec le budget donné
    surface_possible = round(budget / (predicted / surface)) if budget > 0 and predicted > 0 else None

    return {
        "predicted": round(predicted),
        "ci_lower": round(max(0, predicted - half_ci)),
        "ci_upper": round(predicted + half_ci),
        "confidence": confidence,
        "price_per_m2": round(predicted / surface) if surface > 0 else 0,
        "city_median": round(city_median) if city_median else None,
        "city_ppm2": round(city_ppm2) if city_ppm2 else None,
        "city_min": round(city_min) if city_min else None,
        "city_max": round(city_max) if city_max else None,
        "market_delta_pct": round(market_delta_pct * 100, 1) if market_delta_pct is not None else None,
        "budget_delta": round(budget - predicted) if budget > 0 else None,
        "surface_possible": surface_possible,
        "r2": round(_metrics["r2"], 3),
        "rmse": round(_metrics["rmse"]),
    }


def get_dataset_summary(top: int = 7) -> dict:
    """Training sample composition: listings per source and the most represented cities."""
    if _df_clean is None:
        return {}
    n = len(_df_clean)
    sources = _df_clean["source"].value_counts()
    known = _city_stats[_city_stats["city"] != UNKNOWN_CITY]
    cities = known.sort_values("count", ascending=False).head(top)
    return {
        "n_samples": n,
        "sources": [{"name": k, "count": int(v), "share": round(v / n * 100, 1)} for k, v in sources.items()],
        "top_cities": [{"name": r.city, "count": int(r["count"]), "median_ppm2": round(float(r.median_ppm2)),
                        "median_price": round(float(r.median_price))} for _, r in cities.iterrows()],
    }


def get_city_distribution(city: str) -> dict:
    if _df_clean is None:
        return {}
    city_data = _df_clean[_df_clean["city"] == city]
    prices = city_data["price"].dropna().tolist()
    ppm2 = city_data["price_per_m2"].dropna().tolist()
    return {
        "prices": [round(p) for p in prices[:200]],
        "price_per_m2": [round(p) for p in ppm2[:200]],
        "count": len(prices),
    }


def search_properties(query: str = "", city: str = "", min_price: float = 0, 
                     max_price: float = 999999999, limit: int = 20) -> list:
    """Rechercher des propriétés dans la base de données."""
    if _df_clean is None or _city_stats is None:
        return []
    
    df = _df_clean.copy()
    
    # Filtrer par ville si spécifiée
    if city:
        df = df[df["city"].str.lower() == city.lower()]
    
    # Filtrer par prix
    df = df[(df["price"] >= min_price) & (df["price"] <= max_price)]
    
    # Filtrer par recherche texte (villes contenant la requête)
    if query:
        query_lower = query.lower()
        df = df[df["city"].str.lower().str.contains(query_lower, na=False)]
    
    # Trier et limiter
    results = df.nlargest(limit, "price")[["city", "price", "surface_m2", "bedrooms", 
                                             "bathrooms", "price_per_m2"]].to_dict("records")
    
    # Formater les résultats
    formatted = []
    for r in results:
        formatted.append({
            "city": r["city"],
            "price": round(float(r["price"])),
            "surface": round(float(r["surface_m2"])),
            "bedrooms": int(r["bedrooms"]) if pd.notna(r["bedrooms"]) else 0,
            "bathrooms": int(r["bathrooms"]) if pd.notna(r["bathrooms"]) else 0,
            "price_per_m2": round(float(r["price_per_m2"])),
        })
    
    return formatted
