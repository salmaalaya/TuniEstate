"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 EstateMind — Tunisian Real Estate Price Engine               ║
║                         BO3 : Estimate prices with confidence                ║
╚══════════════════════════════════════════════════════════════════════════════╝

Architecture du pipeline :
  1. Chargement & audit des données brutes
  2. Parsing & nettoyage (extraction numérique depuis textes web)
  3. Feature engineering (score équipements, clustering géographique…)
  4. Pipeline scikit-learn (preprocessing + modèle)
  5. Évaluation RMSE / R²
  6. Estimation d'incertitude (variance inter-arbres RF + IQR RMSE)
  7. Explainabilité (feature importances + Permutation Importance comme proxy SHAP)
  8. Interprétation business (over/under-priced detection)
  9. Exemple de prédiction annotée

Dépendances principales : scikit-learn, pandas, numpy, matplotlib
Optionnel (non bloquant) : xgboost, shap
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
# ==============================================================================
# 0. IMPORTS
# ==============================================================================
import os
import re
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # backend sans écran
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ── Paramètres globaux ────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[1]
# Raw Mubawab export (not versioned). Override with: python ml/price_pipeline.py path/to/raw.csv
DATA_PATH   = sys.argv[1] if len(sys.argv) > 1 else os.getenv("RAW_LISTINGS_CSV", str(ROOT / "data" / "raw" / "mubawab_initial.csv"))
RANDOM_SEED = 42
TEST_SIZE   = 0.20
OUTPUT_DIR  = ROOT / "ml" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 1. CHARGEMENT & AUDIT RAPIDE
# ==============================================================================
# Pourquoi : on lit l'intégralité du CSV puis on filtre category='vente'
# pour n'avoir que les annonces de vente (et non location/vacances).
# ==============================================================================

def load_raw(path: str) -> pd.DataFrame:
    """Charge le CSV brut et filtre les ventes d'appartements."""
    df = pd.read_csv(path)
    print(f"[LOAD] Données brutes : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    df = df[df["category"] == "vente"].copy()
    print(f"[LOAD] Après filtre 'vente' : {df.shape[0]} lignes")
    return df


# ==============================================================================
# 2. PARSING & NETTOYAGE
# ==============================================================================
# Le dataset Mubawab contient des données texte semi-structurées extraites du HTML
# (espaces insécables, tabulations, unités collées).  On extrait la valeur numérique
# propre depuis chaque colonne textuelle.
# ==============================================================================

def _extract_first_int(text: str) -> float | None:
    """Extrait le premier entier d'une chaîne."""
    if not isinstance(text, str):
        return None
    digits = re.findall(r"\d+", text.replace("\xa0", "").replace(" ", ""))
    return float(digits[0]) if digits else None


def parse_price(text: str) -> float | None:
    """
    Convertit '635 000 TND' → 635000.0
    Retourne None si prix à consulter ou manquant.
    """
    if not isinstance(text, str) or "consulter" in text.lower():
        return None
    raw = re.sub(r"[^\d]", "", text)       # supprime tout sauf chiffres
    return float(raw) if raw else None


def parse_surface(text: str) -> float | None:
    """
    '129\\n\\t\\t\\t\\t\\t\\tm²' → 129.0
    Ignore les valeurs texte comme 'Haut standing'.
    """
    val = _extract_first_int(text)
    # sanity-check : surface d'appartement < 2000 m²
    return val if (val and 1 <= val <= 2000) else None


def _flag_feature(features_str: str, keyword: str) -> int:
    """Retourne 1 si le mot-clé est dans la liste d'équipements."""
    if not isinstance(features_str, str):
        return 0
    return int(keyword.lower() in features_str.lower())


def build_equipment_score(df: pd.DataFrame) -> pd.Series:
    """
    Calcule un score (0–10) basé sur la présence d'équipements premium.
    Chaque équipement vaut 1 point — c'est une agrégation robuste qui évite
    la création de dizaines de colonnes binaires sparse.
    """
    premium = [
        "Ascenseur", "Climatisation", "Chauffage central", "Sécurité",
        "Double vitrage", "Porte blindée", "Cuisine équipée",
        "Garage", "Piscine", "Terrasse"
    ]
    scores = pd.Series(0, index=df.index)
    for feat in premium:
        scores += df["extra_features"].apply(lambda x: _flag_feature(x, feat))
    return scores.clip(upper=10)


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline de nettoyage et feature engineering.

    Étapes :
      - Parsing prix / surface / pièces
      - Suppression outliers prix (< 47k ou > 4.5M TND)
      - Suppression surface aberrante
      - Remplissage valeurs manquantes catégorielles par 'Inconnu'
      - Score équipements
      - Prix au m²
    """
    df = df.copy()

    # ── Colonnes numériques parsées ──────────────────────────────────────────
    df["price"]     = df["price_text"].apply(parse_price)
    df["surface"]   = df["surface_text"].apply(parse_surface)
    df["rooms"]     = df["rooms_text"].apply(_extract_first_int)
    df["bedrooms"]  = df["bedrooms_text"].apply(_extract_first_int)
    df["bathrooms"] = df["bathrooms_text"].apply(_extract_first_int)

    # ── Suppression lignes sans prix ni surface ──────────────────────────────
    df = df.dropna(subset=["price", "surface"])
    print(f"[CLEAN] Après drop prix+surface null : {len(df)} lignes")

    # ── Filtrage outliers prix ───────────────────────────────────────────────
    # Borne basse 47k TND (~14k€) : seuil réaliste pour un appartement en Tunisie
    # Borne haute 4.5M TND : les 'milliards' sont des erreurs de saisie
    df = df[(df["price"] >= 47_000) & (df["price"] <= 4_500_000)]
    print(f"[CLEAN] Après filtre prix [47k–4.5M TND] : {len(df)} lignes")

    # ── Filtrage outliers surface ────────────────────────────────────────────
    df = df[(df["surface"] >= 20) & (df["surface"] <= 800)]
    print(f"[CLEAN] Après filtre surface [20–800 m²] : {len(df)} lignes")

    # ── Normalisation catégorielles ──────────────────────────────────────────
    for col in ["city", "etat_general", "standing", "orientation"]:
        df[col] = df[col].fillna("Inconnu").str.strip()

    # ── Feature engineering ──────────────────────────────────────────────────
    df["equipment_score"] = build_equipment_score(df)

    # Prix au m² (utile pour détection over/under-priced plus tard)
    df["price_per_m2"] = df["price"] / df["surface"]

    print(f"[CLEAN] Dataset final : {len(df)} lignes prêtes pour le modèle")
    return df


# ==============================================================================
# 3. SÉLECTION DES FEATURES & TARGET
# ==============================================================================

NUMERIC_FEATURES = [
    "surface",
    "rooms",
    "bedrooms",
    "bathrooms",
    "latitude",
    "longitude",
    "equipment_score",
]

CATEGORICAL_FEATURES = [
    "city",
    "etat_general",
    "standing",
    "orientation",
]

TARGET = "price"


def select_features(df: pd.DataFrame):
    """
    Retourne (X, y) en sélectionnant uniquement les colonnes utiles.
    Les colonnes avec trop peu de données restent (l'imputer les gérera).
    """
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[features].copy()
    y = df[TARGET].copy()
    print(f"[FEATURES] X shape : {X.shape}  |  y shape : {y.shape}")
    print(f"[FEATURES] Numériques : {NUMERIC_FEATURES}")
    print(f"[FEATURES] Catégorielles : {CATEGORICAL_FEATURES}")
    return X, y


# ==============================================================================
# 4. PIPELINE SCIKIT-LEARN
# ==============================================================================
# On utilise ColumnTransformer pour appliquer des transformations différentes
# selon le type de colonne :
#   - Numériques  → imputation par médiane + StandardScaler
#   - Catégorielles → imputation par 'Inconnu' + OneHotEncoder
#
# Pourquoi la médiane et non la moyenne ? La distribution des prix est asymétrique
# (right-skewed) ; la médiane est plus robuste aux outliers résiduels.
# ==============================================================================

def build_preprocessor() -> ColumnTransformer:
    """Construit le ColumnTransformer de preprocessing."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Inconnu")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline,  NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ], remainder="drop")

    return preprocessor


def build_rf_pipeline() -> Pipeline:
    """
    Pipeline complet : preprocessing + Random Forest.

    Random Forest est choisi comme modèle principal car :
      • Gère naturellement les non-linéarités (ex. effet ville, standing)
      • Robuste aux outliers résiduels
      • Fournit une variance inter-arbres → proxy d'incertitude natif
      • Calcule les feature importances sans package externe
    """
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    ])


def build_ridge_pipeline() -> Pipeline:
    """Pipeline de référence : Ridge Regression (baseline linéaire)."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", Ridge(alpha=10.0)),
    ])


# ==============================================================================
# 5. ENTRAÎNEMENT & ÉVALUATION
# ==============================================================================

def evaluate_model(name: str, pipeline: Pipeline, X_train, X_test, y_train, y_test):
    """
    Entraîne, évalue et retourne les métriques.

    Métriques retenues :
      - RMSE : erreur en TND — directement interprétable par les métiers
      - R²   : part de variance expliquée (1 = parfait)
    """
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    # Cross-validation 5-fold sur l'ensemble d'entraînement pour détecter l'overfitting
    cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)

    print(f"\n{'─'*55}")
    print(f"  Modèle : {name}")
    print(f"  RMSE  (test)  : {rmse:>12,.0f} TND")
    print(f"  R²    (test)  : {r2:>12.4f}")
    print(f"  R²    (CV 5F) : {cv_r2.mean():.4f}  ± {cv_r2.std():.4f}")
    print(f"{'─'*55}")

    return {"name": name, "pipeline": pipeline, "rmse": rmse, "r2": r2,
            "y_pred": y_pred, "y_test": y_test}


# ==============================================================================
# 6. ESTIMATION DE L'INCERTITUDE
# ==============================================================================
# Deux approches combinées :
#   A) Variance inter-arbres (Random Forest) :
#      Chaque arbre prédit indépendamment ; l'écart-type des prédictions
#      est un proxy de l'incertitude du modèle sur cet exemple précis.
#      → Intervalles adaptatifs (plus larges pour les cas ambigus)
#
#   B) Fallback RMSE (±1.28σ ≈ 80% CI) :
#      Utilisé pour tout modèle non-RF ou quand la variance arbre est nulle.
# ==============================================================================

def predict_with_confidence(
    pipeline: Pipeline,
    X: pd.DataFrame,
    rmse: float,
    z: float = 1.28,    # 1.28σ → ~80% CI  |  1.645σ → 90%  |  1.96σ → 95%
) -> pd.DataFrame:
    """
    Retourne un DataFrame avec :
      predicted_price, ci_lower, ci_upper, uncertainty_source
    """
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X)

    results = []

    if isinstance(model, RandomForestRegressor):
        # Prédiction arbre par arbre
        tree_preds = np.array([tree.predict(X_transformed) for tree in model.estimators_])
        # mean et std par ligne
        mean_pred = tree_preds.mean(axis=0)
        std_pred  = tree_preds.std(axis=0)

        for i in range(len(X)):
            half = max(z * std_pred[i], z * rmse * 0.5)   # plancher = ½ RMSE
            results.append({
                "predicted_price": mean_pred[i],
                "ci_lower": max(0, mean_pred[i] - half),
                "ci_upper": mean_pred[i] + half,
                "uncertainty_std": std_pred[i],
                "uncertainty_source": "RF_tree_variance",
            })
    else:
        # Fallback basé sur le RMSE global
        preds = model.predict(X_transformed)
        for p in preds:
            half = z * rmse
            results.append({
                "predicted_price": p,
                "ci_lower": max(0, p - half),
                "ci_upper": p + half,
                "uncertainty_std": rmse,
                "uncertainty_source": "RMSE_based",
            })

    return pd.DataFrame(results)


# ==============================================================================
# 7. EXPLAINABILITÉ
# ==============================================================================
# Deux niveaux :
#   A) Feature Importance MDI (Mean Decrease Impurity) — rapide, natif RF
#      ⚠ Peut sur-évaluer les features à haute cardinalité
#
#   B) Permutation Importance — plus fiable (mesure l'impact réel sur la performance)
#      Équivalent fonctionnel de SHAP pour les projets sans accès réseau.
#      (En production, remplacer par shap.TreeExplainer pour des valeurs individuelles)
# ==============================================================================

def compute_feature_names(pipeline: Pipeline) -> list[str]:
    """Reconstruit les noms de features après OneHotEncoding."""
    prep = pipeline.named_steps["preprocessor"]
    num_names  = NUMERIC_FEATURES
    cat_encoder = prep.named_transformers_["cat"].named_steps["encoder"]
    cat_names  = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    return num_names + cat_names


def plot_feature_importance(pipeline: Pipeline, X_test, y_test,
                             top_n: int = 20) -> plt.Figure:
    """
    Produit deux graphiques côte à côte :
      1. MDI Feature Importance (importance RF native)
      2. Permutation Importance (proxy SHAP — mesure l'impact réel)
    """
    model       = pipeline.named_steps["model"]
    feature_names = compute_feature_names(pipeline)

    # ── MDI Importances ──────────────────────────────────────────────────────
    mdi = model.feature_importances_
    mdi_df = pd.DataFrame({"feature": feature_names, "importance": mdi})
    mdi_df = mdi_df.nlargest(top_n, "importance")

    # ── Permutation Importances ───────────────────────────────────────────────
    prep  = pipeline.named_steps["preprocessor"]
    X_t   = prep.transform(X_test)
    perm  = permutation_importance(model, X_t, y_test,
                                   n_repeats=10, random_state=RANDOM_SEED, n_jobs=-1)
    perm_df = pd.DataFrame({
        "feature":    feature_names,
        "importance": perm.importances_mean,
    }).nlargest(top_n, "importance")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("EstateMind — Feature Explainability", fontsize=15, fontweight="bold")

    for ax, df_, title in zip(axes,
                               [mdi_df, perm_df],
                               ["MDI Feature Importance (RF natif)",
                                "Permutation Importance (proxy SHAP)"]):
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df_)))[::-1]
        bars = ax.barh(df_["feature"][::-1], df_["importance"][::-1], color=colors)
        ax.set_xlabel("Importance")
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)

    plt.tight_layout()
    return fig


# ==============================================================================
# 8. DÉTECTION OVER / UNDER-PRICED (Interprétation Business)
# ==============================================================================
# Logique :
#   - On calcule le résidu normalisé : (prix_réel - prix_prédit) / prix_prédit
#   - Over-priced  : résidu > +20%  → vendeur demande trop cher
#   - Under-priced : résidu < -20% → bonne affaire potentielle
#   - Ce seuil est paramétrable selon la tolérance marché.
# ==============================================================================

OVERPRICE_THRESHOLD  =  0.20   # +20%
UNDERPRICE_THRESHOLD = -0.20   # -20%


def detect_pricing_anomalies(df: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Ajoute les colonnes de décision business.
    Retourne le DataFrame enrichi avec la colonne 'verdict'.
    """
    df = df.copy()
    df["predicted_price"] = y_pred
    df["residual_pct"] = (df[TARGET] - df["predicted_price"]) / df["predicted_price"]

    def verdict(r):
        if r > OVERPRICE_THRESHOLD:
            return "⚠️  OVER-PRICED"
        elif r < UNDERPRICE_THRESHOLD:
            return "🟢 UNDER-PRICED"
        else:
            return "✅  FAIR PRICE"

    df["verdict"] = df["residual_pct"].apply(verdict)
    return df


def print_business_summary(df_annotated: pd.DataFrame):
    """Affiche un résumé business des anomalies de prix."""
    counts = df_annotated["verdict"].value_counts()
    total  = len(df_annotated)
    print("\n" + "═"*55)
    print("  📊 ANALYSE BUSINESS — Répartition des prix")
    print("═"*55)
    for verdict, n in counts.items():
        pct = n / total * 100
        print(f"  {verdict:30s}  {n:5d} biens  ({pct:.1f}%)")
    print("═"*55)

    # Exemple d'opportunités
    underpriced = df_annotated[df_annotated["verdict"].str.contains("UNDER")]
    if not underpriced.empty:
        print("\n  💡 Top 5 meilleures opportunités (sous-évalués) :")
        cols = ["city", "surface", TARGET, "predicted_price", "residual_pct"]
        cols_avail = [c for c in cols if c in underpriced.columns]
        sample = underpriced.nsmallest(5, "residual_pct")[cols_avail]
        for _, row in sample.iterrows():
            discount = abs(row["residual_pct"]) * 100
            print(f"    • {row['city']:20s} | {row['surface']:.0f}m² | "
                  f"Réel: {row[TARGET]:,.0f} TND | "
                  f"Estimé: {row['predicted_price']:,.0f} TND | "
                  f"Réduction: -{discount:.1f}%")


# ==============================================================================
# 9. EXEMPLE DE PRÉDICTION INDIVIDUELLE
# ==============================================================================

def example_prediction(pipeline: Pipeline, rmse: float):
    """
    Simule une nouvelle demande de valorisation immobilière.
    Reproduit l'output attendu par le business :
      Predicted price: 250,000 TND
      Confidence interval: [230,000 – 270,000]
    """
    new_property = pd.DataFrame([{
        "surface":          115,
        "rooms":            3,
        "bedrooms":         2,
        "bathrooms":        1,
        "latitude":         36.85,
        "longitude":        10.32,
        "equipment_score":  7,
        "city":             "La Marsa",
        "etat_general":     "Bon état / habitable",
        "standing":         "Inconnu",
        "orientation":      "Inconnu",
    }])

    ci_df = predict_with_confidence(pipeline, new_property, rmse)
    row   = ci_df.iloc[0]

    print("\n" + "═"*55)
    print("  🏠 EXEMPLE DE PRÉDICTION — Appartement S+2 La Marsa")
    print("═"*55)
    print(f"  Surface         : 115 m²")
    print(f"  Pièces          : 3  |  Chambres : 2")
    print(f"  Ville           : La Marsa")
    print(f"  Score équipements : 7/10")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  💰 Prix estimé        : {row['predicted_price']:>12,.0f} TND")
    print(f"  📊 Intervalle 80%     : [{row['ci_lower']:,.0f} – {row['ci_upper']:,.0f}] TND")
    print(f"  📏 Incertitude (std)  : {row['uncertainty_std']:>12,.0f} TND")
    print(f"  🔍 Source incertitude : {row['uncertainty_source']}")
    print(f"  💵 Prix au m² estimé  : {row['predicted_price']/115:>12,.0f} TND/m²")
    print("═"*55)


# ==============================================================================
# 10. VISUALISATIONS COMPLÉMENTAIRES
# ==============================================================================

def plot_diagnostics(results: dict) -> plt.Figure:
    """
    Graphiques de diagnostic du modèle :
      1. Réel vs Prédit (scatter)
      2. Distribution des résidus
      3. Prix médian par ville (top 15)
    """
    y_test = results["y_test"]
    y_pred = results["y_pred"]
    residuals = y_test - y_pred

    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(f"EstateMind — Diagnostics modèle : {results['name']}", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(1, 3, figure=fig)

    # ── 1. Réel vs Prédit ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.scatter(y_test/1000, y_pred/1000, alpha=0.3, s=15, color="#2E86AB")
    lims = [min(y_test.min(), y_pred.min())/1000,
            max(y_test.max(), y_pred.max())/1000]
    ax1.plot(lims, lims, "r--", lw=1.5, label="Idéal")
    ax1.set_xlabel("Prix réel (k TND)")
    ax1.set_ylabel("Prix prédit (k TND)")
    ax1.set_title(f"Réel vs Prédit\nR² = {results['r2']:.3f}")
    ax1.legend(fontsize=8)
    ax1.spines[["top","right"]].set_visible(False)

    # ── 2. Distribution des résidus ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.hist(residuals/1000, bins=60, color="#A23B72", edgecolor="white", linewidth=0.3)
    ax2.axvline(0, color="k", linestyle="--", lw=1.5)
    ax2.set_xlabel("Résidu (k TND)")
    ax2.set_ylabel("Fréquence")
    ax2.set_title(f"Distribution des résidus\nRMSE = {results['rmse']/1000:.1f} k TND")
    ax2.spines[["top","right"]].set_visible(False)

    # ── 3. Prix médian par ville (top 15) ────────────────────────────────────
    # Recalculé depuis les index du test set
    ax3 = fig.add_subplot(gs[2])
    # Placeholder avec données agrégées (les vraies sont dans le df principal)
    ax3.text(0.5, 0.5, "Prix médian par ville\n(voir analyse business)",
             ha="center", va="center", fontsize=11, transform=ax3.transAxes,
             color="gray")
    ax3.set_title("Prix médian par ville")
    ax3.spines[["top","right","left","bottom"]].set_visible(False)
    ax3.set_xticks([]); ax3.set_yticks([])

    plt.tight_layout()
    return fig


def plot_city_prices(df_clean: pd.DataFrame) -> plt.Figure:
    """Graphique prix médian par ville (top 15 par volume)."""
    top_cities = df_clean["city"].value_counts().head(15).index
    city_stats = (df_clean[df_clean["city"].isin(top_cities)]
                  .groupby("city")["price"]
                  .agg(["median", "count"])
                  .sort_values("median", ascending=True))

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(city_stats)))
    bars = ax.barh(city_stats.index, city_stats["median"]/1000, color=colors)

    for bar, (_, row) in zip(bars, city_stats.iterrows()):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                f"{row['median']/1000:.0f}k ({row['count']:.0f})",
                va="center", fontsize=8)

    ax.set_xlabel("Prix médian (k TND)")
    ax.set_title("EstateMind — Prix médian par ville (Top 15)", fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    return fig


# ==============================================================================
# MAIN — ORCHESTRATION COMPLÈTE
# ==============================================================================

def main():
    print("\n" + "█"*60)
    print("█" + " " * 16 + "EstateMind BO3 Pipeline" + " " * 19 + "█")
    print("█"*60)

    # ── Step 1 : Chargement ──────────────────────────────────────────────────
    df_raw = load_raw(DATA_PATH)

    # ── Step 2 : Nettoyage + Feature Engineering ─────────────────────────────
    df_clean = clean_and_engineer(df_raw)

    # ── Step 3 : Features & Target ───────────────────────────────────────────
    X, y = select_features(df_clean)

    # ── Step 4 : Split ───────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    print(f"\n[SPLIT] Train : {len(X_train)}  |  Test : {len(X_test)}")

    # ── Step 5 : Entraînement des modèles ────────────────────────────────────
    rf_pipeline    = build_rf_pipeline()
    ridge_pipeline = build_ridge_pipeline()

    rf_results    = evaluate_model("Random Forest",     rf_pipeline,    X_train, X_test, y_train, y_test)
    ridge_results = evaluate_model("Ridge Regression",  ridge_pipeline, X_train, X_test, y_train, y_test)

    best = rf_results  # RF domine généralement sur les données immobilières non-linéaires

    # ── Step 6 : Visualisations ───────────────────────────────────────────────
    print("\n[VIZ] Génération des graphiques...")

    fig_diag = plot_diagnostics(best)
    fig_diag.savefig(OUTPUT_DIR / "diagnostics.png", dpi=150, bbox_inches="tight")

    fig_fi = plot_feature_importance(best["pipeline"], X_test, y_test)
    fig_fi.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")

    fig_city = plot_city_prices(df_clean)
    fig_city.savefig(OUTPUT_DIR / "city_prices.png", dpi=150, bbox_inches="tight")

    print("[VIZ] Graphiques sauvegardés.")

    # ── Step 7 : Détection anomalies business ────────────────────────────────
    # On annote l'ensemble de test
    df_test_annot = df_clean.loc[X_test.index].copy()
    df_test_annot = detect_pricing_anomalies(df_test_annot, best["y_pred"])
    print_business_summary(df_test_annot)

    # Export CSV des biens annotés
    df_test_annot.to_csv(OUTPUT_DIR / "predictions_annotees.csv", index=False)
    print(f"\n[EXPORT] predictions_annotees.csv sauvegardé ({len(df_test_annot)} lignes)")

    # ── Step 8 : Exemple de prédiction ───────────────────────────────────────
    example_prediction(best["pipeline"], best["rmse"])

    print("\n✅ Pipeline EstateMind terminé avec succès.\n")
    return best, df_test_annot


if __name__ == "__main__":
    best_model, annotated_df = main()
