"""
Zone recommender: ranks neighbourhoods for a budget, property type and set of
buyer priorities. Base zone profiles are blended with live SARIMA governorate
figures (median price per m² and year-over-year growth) when they are available.
"""
from __future__ import annotations

ZONES: dict[str, list[dict]] = {
    "Tunis": [
        {"zone": "La Marsa", "base_ppm2": 2900, "base_score": 82, "avantages": ["Bord de mer", "Bien cotée", "Investissement"], "base_trend": 5.2},
        {"zone": "El Menzah", "base_ppm2": 2600, "base_score": 78, "avantages": ["Centre accessible", "Calme", "Écoles"], "base_trend": 4.1},
        {"zone": "Ariana Ville", "base_ppm2": 2200, "base_score": 74, "avantages": ["Bon rapport qualité/prix", "Transport"], "base_trend": 3.8},
        {"zone": "Manouba", "base_ppm2": 1750, "base_score": 68, "avantages": ["Prix attractif", "Spacieux"], "base_trend": 2.9},
    ],
    "Sousse": [
        {"zone": "Sousse Centre", "base_ppm2": 2700, "base_score": 80, "avantages": ["Hyper centre", "Forte demande"], "base_trend": 6.1},
        {"zone": "Khzema Est", "base_ppm2": 2100, "base_score": 85, "avantages": ["Proche centre", "Évolution forte", "Locatif"], "base_trend": 7.2},
        {"zone": "Hammam Sousse", "base_ppm2": 1900, "base_score": 76, "avantages": ["Bon investissement", "Calme"], "base_trend": 4.5},
        {"zone": "Akouda", "base_ppm2": 1650, "base_score": 70, "avantages": ["Plus spacieux", "Prix doux"], "base_trend": 3.1},
    ],
    "Sfax": [
        {"zone": "Sfax Centre", "base_ppm2": 1900, "base_score": 79, "avantages": ["Économique", "Locatif fort"], "base_trend": 5.8},
        {"zone": "Route Teniour", "base_ppm2": 1600, "base_score": 83, "avantages": ["Meilleur rapport qualité/prix", "Calme"], "base_trend": 6.2},
        {"zone": "Chihia", "base_ppm2": 1380, "base_score": 72, "avantages": ["Très abordable", "Spacieux"], "base_trend": 3.4},
    ],
    "Nabeul": [
        {"zone": "Nabeul Centre", "base_ppm2": 2000, "base_score": 77, "avantages": ["Bord de mer proche", "Tourisme"], "base_trend": 4.9},
        {"zone": "Hammamet", "base_ppm2": 2550, "base_score": 81, "avantages": ["Touristique", "Forte demande", "Été"], "base_trend": 5.5},
        {"zone": "Hammamet Nord", "base_ppm2": 2200, "base_score": 79, "avantages": ["Résidentiel", "Calme"], "base_trend": 4.2},
    ],
    "Monastir": [
        {"zone": "Monastir Centre", "base_ppm2": 2100, "base_score": 80, "avantages": ["Bord de mer", "Aéroport proche"], "base_trend": 5.1},
        {"zone": "Ksar Hellal", "base_ppm2": 1600, "base_score": 74, "avantages": ["Abordable", "En croissance"], "base_trend": 4.3},
    ],
    "Bizerte": [
        {"zone": "Bizerte Centre", "base_ppm2": 1780, "base_score": 76, "avantages": ["Bord de mer", "Calme"], "base_trend": 3.8},
        {"zone": "Menzel Bourguiba", "base_ppm2": 1420, "base_score": 71, "avantages": ["Très abordable", "Spacieux"], "base_trend": 2.9},
    ],
    "Ariana": [
        {"zone": "Ariana Soghra", "base_ppm2": 2380, "base_score": 78, "avantages": ["Proche Tunis", "Transport"], "base_trend": 4.6},
        {"zone": "Riadh Andalous", "base_ppm2": 2150, "base_score": 82, "avantages": ["Résidentiel calme", "Bon investissement"], "base_trend": 5.3},
        {"zone": "Ettadhamen", "base_ppm2": 1700, "base_score": 69, "avantages": ["Prix accessibles"], "base_trend": 2.8},
    ],
    "Manouba": [
        {"zone": "Manouba Centre", "base_ppm2": 1750, "base_score": 72, "avantages": ["Abordable", "Spacieux"], "base_trend": 3.1},
        {"zone": "Oued Ellil", "base_ppm2": 1520, "base_score": 74, "avantages": ["Très abordable", "Calme", "En développement"], "base_trend": 4.2},
    ],
}

TYPE_MULTIPLIER = {"appartement": 1.0, "maison": 1.3, "villa": 1.8, "terrain": 0.45}
TYPICAL_SURFACE = {"appartement": 100, "maison": 130, "villa": 200, "terrain": 300}


def _has(avantages: list[str], *words: str) -> bool:
    return any(w in a.lower() for a in avantages for w in words)


def recommend(budget: float, ville: str, type_bien: str, priorities: list[str],
              gov_summary: dict | None = None) -> dict:
    """Return zones sorted by score. `gov_summary` is a SARIMA summary row for `ville`."""
    zones = ZONES.get(ville, ZONES["Tunis"])
    real_ppm2 = gov_summary.get("prix_median") if gov_summary else None
    real_trend = gov_summary.get("croissance_yoy") if gov_summary else None

    mult = TYPE_MULTIPLIER.get(type_bien, 1.0)
    surface = TYPICAL_SURFACE.get(type_bien, 100)
    ref = zones[0]

    out = []
    for z in zones:
        ppm2 = round((real_ppm2 * z["base_ppm2"] / ref["base_ppm2"] if real_ppm2 else z["base_ppm2"]) * mult)
        price = round(ppm2 * surface)
        trend = (round(real_trend + (z["base_trend"] - ref["base_trend"]) * 0.5, 1)
                 if real_trend is not None else z["base_trend"])

        score = z["base_score"]
        over = price / budget - 1 if budget > 0 else 0
        if over > 0:  # out-of-budget zones lose up to 30 points, proportionally to the overshoot
            score -= min(30, round(over * 60))
        if "prix" in priorities and price <= budget:
            score += 10
        if "investissement" in priorities and trend > 4:
            score += 8
        if "centre" in priorities and _has(z["avantages"], "centre"):
            score += 5
        if "securite" in priorities and _has(z["avantages"], "calme", "résidentiel"):
            score += 6
        if "transport" in priorities and _has(z["avantages"], "transport", "aéroport"):
            score += 6

        out.append({"zone": z["zone"], "price": price, "ppm2": ppm2, "score": max(0, min(score, 99)),
                    "avantages": z["avantages"], "trend": trend})

    out.sort(key=lambda x: x["score"], reverse=True)
    return {"zones": out, "ville": ville, "type_bien": type_bien,
            "data_source": "sarima" if real_ppm2 else "modele"}
