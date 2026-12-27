"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          TuniEstate — Application Client Interactive                         ║
║          Estimation de prix immobilier • Marché Tunisien                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Améliorations v2 :
  • Renommage complet → TuniEstate
  • Champs supplémentaires : étage, type transaction, délai recherche
  • Score de confiance visuel (jauge animée)
  • Comparaison automatique des 3 villes similaires
  • Export résultats en CSV
  • Historique des estimations (session)
  • Tooltips d'aide sur chaque champ
  • Refonte visuelle des cartes résultats
  • Logo TuniEstate avec accent drapeau tunisien

Mode d'emploi :
  1. pip install scikit-learn pandas numpy matplotlib
  2. python desktop/tuniestate_desktop.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
# ==============================================================================
# 0. IMPORTS
# ==============================================================================
import os
import re
import csv
import sys
import warnings
import datetime
import threading
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ==============================================================================
# 1. CONFIGURATION GLOBALE
# ==============================================================================

ROOT       = Path(__file__).resolve().parents[1]
# Raw Mubawab export; if missing, the app asks you to pick a CSV at startup.
DATA_PATH  = os.getenv("RAW_LISTINGS_CSV", str(ROOT / "data" / "raw" / "mubawab_initial.csv"))
OUTPUT_DIR = ROOT / "desktop" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

APP_NAME    = "TuniEstate"
APP_VERSION = "v2.0"
APP_SLOGAN  = "Intelligence Artificielle pour l'Immobilier Tunisien"

# ── Palette de couleurs (thème nuit tunisienne) ───────────────────────────────
C = {
    "bg":       "#0C1B2E",   # fond bleu marine profond
    "panel":    "#112236",   # panneaux latéraux
    "card":     "#1A3150",   # cartes résultats
    "card2":    "#162840",   # cartes secondaires
    "accent":   "#E8172C",   # rouge drapeau tunisien
    "accent2":  "#F5A623",   # or / orange — valeurs clés
    "teal":     "#00D4B4",   # turquoise — positif
    "green":    "#2ECC71",   # vert — bonne affaire
    "red":      "#E74C3C",   # rouge — surpayé
    "yellow":   "#F39C12",   # or — neutre
    "text":     "#ECF0F1",   # texte principal
    "dim":      "#7F8C8D",   # texte secondaire
    "border":   "#1E3A5F",   # bordures
    "hover":    "#1E4A7A",   # hover état
    "input":    "#0F2540",   # fond inputs
    "white":    "#FFFFFF",
    "history":  "#0A1F35",   # fond historique
}

FONTS = {
    "title":   ("Segoe UI", 20, "bold"),
    "h2":      ("Segoe UI", 13, "bold"),
    "h3":      ("Segoe UI", 11, "bold"),
    "body":    ("Segoe UI", 10),
    "small":   ("Segoe UI", 9),
    "tiny":    ("Segoe UI", 8),
    "mono":    ("Consolas", 13, "bold"),
    "mono_lg": ("Consolas", 18, "bold"),
}

# Tooltips d'aide
TOOLTIPS = {
    "city":            "Ville où se situe le bien recherché",
    "surface":         "Surface habitable en m² (ex: 90 pour un S+2 standard)",
    "rooms":           "Nombre total de pièces (salon + chambres)",
    "bedrooms":        "Nombre de chambres à coucher uniquement",
    "bathrooms":       "Nombre de salles de bain / douche",
    "etage":           "0 = RDC, 1 = 1er étage… Les étages élevés valent +5-10%",
    "etat_general":    "État actuel du bien — impacte fortement le prix",
    "standing":        "Niveau de finition et de prestige de la résidence",
    "orientation":     "Exposition du bien (Est = soleil matin, Ouest = soleil soir)",
    "equipment_score": "0 = aucun équipement | 5 = standard | 10 = full premium",
    "budget":          "Votre enveloppe maximale — optionnel pour l'analyse",
    "transaction":     "Achat pour habiter ou investissement locatif",
    "delai":           "Urgence de votre projet d'achat",
}


# ==============================================================================
# 2. MOTEUR ML — TuniEstateEngine
# ==============================================================================

class TuniEstateEngine:
    """Moteur ML : charge les données, entraîne RF, prédit avec CI."""

    NUMERIC  = ['surface', 'rooms', 'bedrooms', 'bathrooms',
                'latitude', 'longitude', 'equipment_score', 'etage_num']
    CATEG    = ['city', 'etat_general', 'standing', 'orientation']
    EQUIPMT  = ['Ascenseur', 'Climatisation', 'Chauffage central', 'Sécurité',
                'Double vitrage', 'Porte blindée', 'Cuisine équipée',
                'Garage', 'Piscine', 'Terrasse']

    def __init__(self):
        self.model       = None
        self.rmse        = None
        self.r2          = None
        self.df_clean    = None
        self.city_stats  = None
        self.is_trained  = False

    # ── Parsing helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _pparse_price(t):
        if not isinstance(t, str) or "consulter" in t.lower(): return None
        r = re.sub(r"[^\d]", "", t); return float(r) if r else None

    @staticmethod
    def _parse_surface(t):
        if not isinstance(t, str): return None
        ns = re.findall(r"\d+", t)
        if not ns: return None
        v = float(ns[0]); return v if 20 <= v <= 2000 else None

    @staticmethod
    def _parse_int(t):
        if not isinstance(t, str): return None
        ns = re.findall(r"\d+", t); return float(ns[0]) if ns else None

    @staticmethod
    def _flag(s, kw): return int(isinstance(s, str) and kw.lower() in s.lower())

    # ── Chargement & nettoyage ────────────────────────────────────────────────
    def load_and_clean(self, path: str, cb=None):
        def _p(m, v):
            if cb: cb(m, v)

        _p("Chargement du fichier CSV…", 5)
        df = pd.read_csv(path)
        df = df[df["category"] == "vente"].copy()

        _p("Parsing des colonnes texte…", 18)
        df["price"]     = df["price_text"].apply(self._pparse_price)
        df["surface"]   = df["surface_text"].apply(self._parse_surface)
        df["rooms"]     = df["rooms_text"].apply(self._parse_int)
        df["bedrooms"]  = df["bedrooms_text"].apply(self._parse_int)
        df["bathrooms"] = df["bathrooms_text"].apply(self._parse_int)

        # Étage — extraction numérique depuis colonne texte
        def parse_etage(t):
            if not isinstance(t, str): return 2.0  # médiane par défaut
            t = t.lower().replace("rez-de-chaussée", "0").replace("rdc", "0")
            ns = re.findall(r"\d+", t)
            return float(ns[0]) if ns else 2.0
        df["etage_num"] = df["etage"].apply(parse_etage)

        _p("Filtrage et nettoyage…", 32)
        df = df.dropna(subset=["price", "surface"])
        df = df[(df["price"] >= 47_000) & (df["price"] <= 4_500_000)]
        df = df[(df["surface"] >= 20) & (df["surface"] <= 800)]

        for col in ["city", "etat_general", "standing", "orientation"]:
            df[col] = df[col].fillna("Inconnu").str.strip()

        _p("Feature engineering…", 44)
        df["equipment_score"] = sum(
            df["extra_features"].apply(lambda x: self._flag(x, f))
            for f in self.EQUIPMT
        ).clip(upper=10)
        df["price_per_m2"] = df["price"] / df["surface"]

        self.df_clean = df

        # Stats par ville
        self.city_stats = (
            df.groupby("city").agg(
                median_price=("price", "median"),
                mean_price  =("price", "mean"),
                min_price   =("price", "min"),
                max_price   =("price", "max"),
                count       =("price", "count"),
                median_ppm2 =("price_per_m2", "median"),
                std_price   =("price", "std"),
                lat         =("latitude", "median"),
                lon         =("longitude", "median"),
            ).reset_index()
        )
        self.city_stats = self.city_stats[self.city_stats["count"] >= 3]
        _p("Données prêtes !", 50)

    # ── Entraînement ──────────────────────────────────────────────────────────
    def train(self, cb=None):
        def _p(m, v):
            if cb: cb(m, v)

        _p("Préparation du pipeline ML…", 54)
        df = self.df_clean
        X  = df[self.NUMERIC + self.CATEG].copy()
        y  = df["price"].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42)

        num_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Inconnu")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        prep = ColumnTransformer([
            ("num", num_pipe, self.NUMERIC),
            ("cat", cat_pipe, self.CATEG),
        ])

        _p("Entraînement Random Forest (300 arbres)…", 65)
        pipeline = Pipeline([
            ("prep", prep),
            ("rf",   RandomForestRegressor(
                n_estimators=300, min_samples_leaf=4,
                n_jobs=-1, random_state=42)),
        ])
        pipeline.fit(X_train, y_train)

        _p("Évaluation et validation…", 86)
        y_pred    = pipeline.predict(X_test)
        self.rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        self.r2   = float(r2_score(y_test, y_pred))
        self.model = pipeline
        self._X_test = X_test
        self._y_test = y_test
        self._y_pred = y_pred
        self.is_trained = True
        _p(f"✅  Modèle prêt — R² = {self.r2:.3f}", 100)

    # ── Prédiction ────────────────────────────────────────────────────────────
    def predict(self, inputs: dict) -> dict:
        if not self.is_trained:
            raise RuntimeError("Modèle non entraîné.")

        row = pd.DataFrame([{
            "surface":         float(inputs.get("surface", 100)),
            "rooms":           float(inputs.get("rooms", 3)),
            "bedrooms":        float(inputs.get("bedrooms", 2)),
            "bathrooms":       float(inputs.get("bathrooms", 1)),
            "latitude":        float(inputs.get("latitude", 36.8)),
            "longitude":       float(inputs.get("longitude", 10.18)),
            "equipment_score": float(inputs.get("equipment_score", 5)),
            "etage_num":       float(inputs.get("etage_num", 2)),
            "city":            inputs.get("city", "Inconnu"),
            "etat_general":    inputs.get("etat_general", "Bon état / habitable"),
            "standing":        inputs.get("standing", "Inconnu"),
            "orientation":     inputs.get("orientation", "Inconnu"),
        }])

        prep = self.model.named_steps["prep"]
        rf   = self.model.named_steps["rf"]
        X_t  = prep.transform(row)
        tree_preds = np.array([t.predict(X_t) for t in rf.estimators_]).flatten()

        predicted = float(tree_preds.mean())
        std       = float(tree_preds.std())
        half_ci   = max(1.28 * std, 0.5 * self.rmse)

        # Confiance : basée sur l'incertitude relative (plus std est faible → plus confiant)
        rel_unc = std / predicted if predicted > 0 else 1
        confidence = max(0, min(100, int((1 - rel_unc) * 100)))

        city = inputs.get("city", "")
        mkt  = self.city_stats[self.city_stats["city"] == city]
        city_median = float(mkt["median_price"].values[0]) if len(mkt) else None
        city_ppm2   = float(mkt["median_ppm2"].values[0])  if len(mkt) else None
        city_min    = float(mkt["min_price"].values[0])     if len(mkt) else None
        city_max    = float(mkt["max_price"].values[0])     if len(mkt) else None

        budget = float(inputs.get("budget", 0))
        budget_delta = (budget - predicted) if budget > 0 else None
        market_delta_pct = ((predicted - city_median) / city_median
                            if city_median else None)

        return {
            "predicted":        predicted,
            "ci_lower":         max(0, predicted - half_ci),
            "ci_upper":         predicted + half_ci,
            "std":              std,
            "confidence":       confidence,
            "price_per_m2":     predicted / float(inputs["surface"]),
            "city_median":      city_median,
            "city_ppm2":        city_ppm2,
            "city_min":         city_min,
            "city_max":         city_max,
            "market_delta_pct": market_delta_pct,
            "budget_delta":     budget_delta,
            "rmse":             self.rmse,
            "r2":               self.r2,
        }

    # ── Villes similaires ─────────────────────────────────────────────────────
    def similar_cities(self, city: str, n: int = 3) -> list[dict]:
        """Retourne les N villes les plus proches en prix médian."""
        if self.city_stats is None: return []
        row = self.city_stats[self.city_stats["city"] == city]
        if len(row) == 0: return []
        target = float(row["median_price"].values[0])
        others = self.city_stats[self.city_stats["city"] != city].copy()
        others["diff"] = (others["median_price"] - target).abs()
        top = others.nsmallest(n, "diff")
        return top[["city", "median_price", "median_ppm2", "count"]].to_dict("records")

    # ── Feature importance ────────────────────────────────────────────────────
    def feature_importance(self, top_n=10):
        rf   = self.model.named_steps["rf"]
        prep = self.model.named_steps["prep"]
        enc  = prep.named_transformers_["cat"].named_steps["enc"]
        cat_names  = enc.get_feature_names_out(self.CATEG).tolist()
        feat_names = self.NUMERIC + cat_names
        df_fi = pd.DataFrame({"feature": feat_names,
                               "imp":     rf.feature_importances_})
        return df_fi.nlargest(top_n, "imp")


# ==============================================================================
# 3. CONSEILLER — TuniAdvisor (version enrichie)
# ==============================================================================

class TuniAdvisor:
    """Génère des conseils contextualisés selon les résultats de prédiction."""

    @classmethod
    def generate(cls, inputs: dict, pred: dict) -> list[tuple[str, str]]:
        """Retourne liste de (icone+titre, description)."""
        tips = []
        delta  = pred.get("budget_delta")
        mp     = pred.get("market_delta_pct")
        etat   = inputs.get("etat_general", "").lower()
        eq     = float(inputs.get("equipment_score", 5))
        budget = float(inputs.get("budget", 0))
        tx     = inputs.get("transaction", "Achat résidentiel")

        # ── Budget ───────────────────────────────────────────────────────────
        if delta is not None and budget > 0:
            if delta < -80_000:
                tips.append(("💡 Budget serré",
                    f"Il manque {abs(delta):,.0f} TND. Envisagez une surface "
                    f"réduite de ~{int(abs(delta)/2500)} m² ou une ville adjacente."))
            elif delta < -20_000:
                tips.append(("⚠️ Budget limite",
                    f"Écart de {abs(delta):,.0f} TND — négociation nécessaire "
                    f"ou légère révision du budget."))
            elif delta > 100_000:
                tips.append(("✅ Budget confortable",
                    f"Marge de {delta:,.0f} TND. Vous pouvez viser "
                    f"un standing supérieur ou une meilleure localisation."))
            else:
                tips.append(("✅ Budget adéquat",
                    f"Votre budget couvre le bien avec {delta:,.0f} TND de marge."))

        # ── Marché ───────────────────────────────────────────────────────────
        if mp is not None:
            city = inputs.get("city", "")
            if mp > 0.20:
                tips.append(("🔴 Prix au-dessus du marché",
                    f"+{mp*100:.0f}% vs médiane de {city}. Négociez fermement "
                    f"— 10-15% de marge est courant en Tunisie."))
            elif mp > 0.10:
                tips.append(("🟡 Prix légèrement élevé",
                    f"+{mp*100:.0f}% vs médiane. Vérifiez les justificatifs "
                    f"(étage, rénovation récente, vue)."))
            elif mp < -0.20:
                tips.append(("🟢 Excellente opportunité",
                    f"{abs(mp)*100:.0f}% sous la médiane de {city}. "
                    f"Vérifiez les raisons (RDC ? travaux ?) et agissez vite."))
            elif mp < -0.10:
                tips.append(("🟢 Bon prix",
                    f"{abs(mp)*100:.0f}% sous la médiane. "
                    f"Marge de négociation limitée, c'est déjà avantageux."))
            else:
                tips.append(("📊 Prix de marché",
                    f"Aligné avec la médiane de {city}. "
                    f"Marge de négociation d'environ 5%."))

        # ── État du bien ──────────────────────────────────────────────────────
        if "construction" in etat or "neuf" in etat or "project" in etat:
            tips.append(("🏗️ Projet neuf",
                "Frais additionnels : notaire ~3-4% + inscription ~1%. "
                "Vérifiez la date de livraison contractuellement."))
        elif "rénover" in etat:
            surface = float(inputs.get("surface", 100))
            reno_min = int(surface * 300)
            reno_max = int(surface * 600)
            tips.append(("🔧 Travaux à prévoir",
                f"Budget rénovation estimé : {reno_min:,}–{reno_max:,} TND "
                f"pour {surface:.0f} m². Demandez 3 devis avant de vous engager."))
        elif "jamais habité" in etat or "finalisé" in etat:
            tips.append(("✨ Bien neuf livré",
                "Garantie constructeur applicable. "
                "Vérifiez procès-verbal de réception et garantie décennale."))

        # ── Équipements ───────────────────────────────────────────────────────
        if eq >= 8:
            tips.append(("⭐ Équipements premium",
                "Score élevé = valeur sécurisée à la revente. "
                "Ascenseur + parking + sécurité = +12-18% vs sans équipements."))
        elif eq <= 2:
            tips.append(("📦 Équipements limités",
                "Potentiel de valorisation important. Ajouter "
                "climatisation + cuisine équipée peut générer +8-10% de valeur."))

        # ── Investissement ────────────────────────────────────────────────────
        if "invest" in tx.lower():
            pred_price = pred.get("predicted", 0)
            city = inputs.get("city", "")
            city_ppm2 = pred.get("city_ppm2", 3000)
            rent_est = pred_price * 0.055 / 12  # rendement locatif moyen ~5.5%
            tips.append(("📈 Rendement locatif estimé",
                f"Loyer mensuel estimé : {rent_est:,.0f} TND "
                f"(base : rendement brut ~5.5% à {city}). "
                f"Rentabilité nette après charges ~3.5-4%."))

        # ── Étage ─────────────────────────────────────────────────────────────
        etage = float(inputs.get("etage_num", 2))
        if etage == 0:
            tips.append(("🏢 Rez-de-chaussée",
                "RDC = -8-12% vs étages moyens (luminosité, sécurité). "
                "Avantage : pas d'ascenseur nécessaire."))
        elif etage >= 5:
            tips.append(("🌇 Étage élevé",
                "Étage 5+ = prime vue +5-10%. "
                "Vérifiez présence ascenseur — indispensable à ce niveau."))

        # ── Confiance ─────────────────────────────────────────────────────────
        confidence = pred.get("confidence", 70)
        if confidence < 55:
            tips.append(("⚠️ Estimation incertaine",
                "Peu d'annonces similaires dans la base. "
                "Consultez un agent local pour affiner."))
        elif confidence >= 80:
            tips.append(("🎯 Estimation fiable",
                "Profil bien représenté dans la base — "
                "intervalle de confiance étroit."))

        return tips if tips else [("📋 Complétez le formulaire",
                                    "Ajoutez plus de critères pour des conseils ciblés.")]


# ==============================================================================
# 4. INTERFACE GRAPHIQUE — TuniEstateApp
# ==============================================================================

class Tooltip:
    """Bulle d'aide au survol d'un widget."""
    def __init__(self, widget, text):
        self.widget = widget
        self.text   = text
        self.tip    = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _=None):
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text,
                 font=("Segoe UI", 8), wraplength=220,
                 bg="#1A3150", fg="#ECF0F1",
                 relief="flat", padx=8, pady=5).pack()

    def hide(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class TuniEstateApp(tk.Tk):
    """Application principale TuniEstate."""

    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} {APP_VERSION} — Estimation Immobilière Tunisie")
        self.geometry("1280x860")
        self.configure(bg=C["bg"])
        self.resizable(True, True)
        self.minsize(1050, 720)

        self.engine  = TuniEstateEngine()
        self.history = []  # liste des estimations de la session

        self._setup_styles()
        self._build_header()
        self._build_main()
        self._build_status_bar()

        self.after(300, self._start_loading)

    # ── Styles ttk ────────────────────────────────────────────────────────────
    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TFrame",       background=C["bg"])
        s.configure("TLabel",       background=C["bg"], foreground=C["text"],
                    font=FONTS["body"])
        s.configure("TCombobox",    fieldbackground=C["input"],
                    background=C["input"], foreground=C["text"],
                    selectbackground=C["accent"])
        s.configure("Horizontal.TProgressbar",
                    troughcolor=C["border"], background=C["accent"])
        s.configure("TScrollbar",   background=C["border"],
                    troughcolor=C["bg"])

    # ── Header ────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=C["panel"], height=58)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        # Logo TuniEstate avec disque rouge (drapeau tunisien)
        logo_frame = tk.Frame(hdr, bg=C["panel"])
        logo_frame.pack(side="left", padx=(16, 0), pady=8)

        logo_canvas = tk.Canvas(logo_frame, width=36, height=36,
                                bg=C["panel"], highlightthickness=0)
        logo_canvas.pack(side="left", padx=(0, 8))
        logo_canvas.create_oval(2, 2, 34, 34, fill=C["accent"], outline="")
        logo_canvas.create_text(18, 18, text="🏠", font=("Segoe UI", 14))

        text_frame = tk.Frame(logo_frame, bg=C["panel"])
        text_frame.pack(side="left")
        tk.Label(text_frame, text=APP_NAME,
                 font=("Segoe UI", 17, "bold"),
                 bg=C["panel"], fg=C["white"]).pack(anchor="w")
        tk.Label(text_frame, text=APP_SLOGAN,
                 font=FONTS["tiny"], bg=C["panel"], fg=C["dim"]).pack(anchor="w")

        # Boutons droite
        btn_frame = tk.Frame(hdr, bg=C["panel"])
        btn_frame.pack(side="right", padx=14, pady=10)

        self._hdr_btn(btn_frame, "📂 CSV",        self._change_file)
        self._hdr_btn(btn_frame, "📜 Historique", self._show_history)
        self._hdr_btn(btn_frame, "💾 Exporter",   self._export_csv)

        # Indicateur modèle
        self.model_indicator = tk.Label(hdr, text="⏳ Chargement…",
                                        font=FONTS["small"],
                                        bg=C["panel"], fg=C["dim"])
        self.model_indicator.pack(side="right", padx=(0, 8))

    def _hdr_btn(self, parent, text, cmd):
        b = tk.Button(parent, text=text, font=FONTS["small"],
                      bg=C["border"], fg=C["text"], relief="flat",
                      cursor="hand2", padx=8, pady=4,
                      activebackground=C["hover"], activeforeground=C["white"],
                      command=cmd)
        b.pack(side="left", padx=3)
        return b

    # ── Layout principal ──────────────────────────────────────────────────────
    def _build_main(self):
        self.main_frame = tk.Frame(self, bg=C["bg"])
        self.main_frame.pack(fill="both", expand=True)

        # Panneau gauche — formulaire
        left = tk.Frame(self.main_frame, bg=C["panel"], width=370)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self._build_form(left)

        # Panneau droit — résultats
        right = tk.Frame(self.main_frame, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True)
        self.results_area = right
        self._build_results_area(right)

    # ── Formulaire ────────────────────────────────────────────────────────────
    def _build_form(self, parent):
        canvas = tk.Canvas(parent, bg=C["panel"], highlightthickness=0)
        vsb    = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        frame  = tk.Frame(canvas, bg=C["panel"])

        frame.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=frame, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # Scroll souris
        def _on_scroll(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_scroll)

        self.form_vars = {}

        # ── Titre ─────────────────────────────────────────────────────────────
        tk.Label(frame, text="Nouvelle estimation",
                 font=FONTS["title"], bg=C["panel"],
                 fg=C["accent"]).pack(pady=(18, 2), padx=18, anchor="w")
        tk.Label(frame, text="Décrivez le bien pour obtenir une estimation",
                 font=FONTS["small"], bg=C["panel"],
                 fg=C["dim"]).pack(padx=18, anchor="w")
        tk.Frame(frame, bg=C["accent"], height=2).pack(
            fill="x", padx=18, pady=(8, 14))

        # ── Helpers ───────────────────────────────────────────────────────────
        def section(icon, title):
            row = tk.Frame(frame, bg=C["panel"])
            row.pack(fill="x", padx=18, pady=(12, 4))
            tk.Label(row, text=icon, font=("Segoe UI", 10),
                     bg=C["panel"], fg=C["accent"]).pack(side="left")
            tk.Label(row, text=f"  {title}", font=("Segoe UI", 9, "bold"),
                     bg=C["panel"], fg=C["dim"]).pack(side="left")

        def field_row(label, key, widget_fn, tooltip=""):
            row = tk.Frame(frame, bg=C["panel"])
            row.pack(fill="x", padx=18, pady=2)
            lbl = tk.Label(row, text=label, font=FONTS["body"],
                           bg=C["panel"], fg=C["text"],
                           width=17, anchor="w")
            lbl.pack(side="left")
            w = widget_fn(row)
            if tooltip:
                Tooltip(lbl, tooltip)
                Tooltip(w,   tooltip)
            return w

        def entry(key, default, unit="", width=7):
            def make(row):
                var = tk.StringVar(value=str(default))
                e = tk.Entry(row, textvariable=var, width=width,
                             bg=C["input"], fg=C["text"],
                             insertbackground=C["accent"],
                             relief="flat", font=FONTS["body"])
                e.pack(side="left", padx=(0, 3))
                if unit:
                    tk.Label(row, text=unit, font=FONTS["small"],
                             bg=C["panel"], fg=C["dim"]).pack(side="left")
                self.form_vars[key] = var
                return e
            return make

        def combo(key, opts, default=None):
            def make(row):
                var = tk.StringVar(value=default or opts[0])
                cb  = ttk.Combobox(row, textvariable=var, values=opts,
                                   state="readonly", width=21,
                                   font=FONTS["small"])
                cb.pack(side="left")
                self.form_vars[key] = var
                return cb
            return make

        # ── Sections du formulaire ─────────────────────────────────────────────

        section("📍", "LOCALISATION")
        field_row("Ville cible", "city",
                  combo("city", [
                      "La Marsa", "La Soukra", "Le Kram", "Ariana Ville",
                      "Hammamet", "Nabeul", "Sousse Ville", "Sahloul",
                      "Raoued", "Tunis", "El Menzah", "Hammam Sousse",
                      "Monastir Ville", "Le Bardo", "Kélibia", "Sfax Ville",
                      "Rades", "Ben Arous", "Bizerte", "Akouda",
                      "Khezama Est", "Nouvelle Medina", "La Manouba",
                      "El Mourouj", "Hammam Lif", "Sidi Hassine",
                      "Djerba", "Sousse Jaouhara", "Sousse Corniche",
                      "Mahdia Ville", "Kairouan Ville", "La Medina",
                      "Carthage", "Ezzahra", "Mégrine", "La Goulette",
                  ], "La Marsa"),
                  TOOLTIPS["city"])

        section("🏢", "CARACTÉRISTIQUES DU BIEN")
        field_row("Surface",       "surface",   entry("surface",   110, "m²"),  TOOLTIPS["surface"])
        field_row("Pièces",        "rooms",     entry("rooms",     3),           TOOLTIPS["rooms"])
        field_row("Chambres",      "bedrooms",  entry("bedrooms",  2),           TOOLTIPS["bedrooms"])
        field_row("Salles de bain","bathrooms", entry("bathrooms", 1),           TOOLTIPS["bathrooms"])
        field_row("Étage",         "etage_num", entry("etage_num", 2, "(0=RDC)"),TOOLTIPS["etage"])

        section("⭐", "QUALITÉ & ÉTAT")
        field_row("État du bien", "etat_general",
                  combo("etat_general", [
                      "Bon état / habitable", "Project neuf",
                      "En cours de construction", "Jamais habité / rénové",
                      "À rénover", "Finalisé",
                  ], "Bon état / habitable"), TOOLTIPS["etat_general"])
        field_row("Standing", "standing",
                  combo("standing", [
                      "Inconnu", "Haut standing", "Moyen standing", "Économique"
                  ]), TOOLTIPS["standing"])
        field_row("Orientation", "orientation",
                  combo("orientation", [
                      "Inconnu", "Est", "Ouest", "Nord", "Sud"
                  ]), TOOLTIPS["orientation"])

        section("🔧", "ÉQUIPEMENTS (0–10)")
        tk.Label(frame, text="0=aucun  |  5=standard  |  10=full premium",
                 font=FONTS["tiny"], bg=C["panel"], fg=C["dim"]
                 ).pack(padx=18, anchor="w")

        eq_row = tk.Frame(frame, bg=C["panel"])
        eq_row.pack(fill="x", padx=18, pady=(4, 0))
        self.eq_var = tk.IntVar(value=6)

        eq_lbl = tk.Label(eq_row, text="6", font=("Consolas", 14, "bold"),
                          bg=C["panel"], fg=C["teal"], width=3)
        eq_lbl.pack(side="right")

        # Barre de couleur custom
        def on_eq(val):
            v = int(float(val))
            eq_lbl.configure(text=str(v))
            color = C["green"] if v >= 7 else C["yellow"] if v >= 4 else C["red"]
            eq_lbl.configure(fg=color)

        eq_scale = tk.Scale(eq_row, from_=0, to=10, orient="horizontal",
                            variable=self.eq_var, command=on_eq,
                            bg=C["panel"], fg=C["text"],
                            troughcolor=C["card"], activebackground=C["teal"],
                            highlightthickness=0, showvalue=False, length=230)
        eq_scale.pack(side="left", fill="x", expand=True)
        self.form_vars["equipment_score"] = self.eq_var
        Tooltip(eq_scale, TOOLTIPS["equipment_score"])

        section("💼", "PROJET")
        field_row("Type de projet", "transaction",
                  combo("transaction", [
                      "Achat résidentiel", "Investissement locatif",
                      "Résidence secondaire", "Commerce",
                  ]), TOOLTIPS["transaction"])
        field_row("Délai de recherche", "delai",
                  combo("delai", [
                      "Urgent (< 1 mois)", "Court terme (1-3 mois)",
                      "Moyen terme (3-6 mois)", "Long terme (> 6 mois)",
                  ]), TOOLTIPS["delai"])

        section("💰", "VOTRE BUDGET")
        field_row("Budget max", "budget", entry("budget", 400000, "TND", 10),
                  TOOLTIPS["budget"])
        tk.Label(frame, text="(optionnel — pour l'analyse d'adéquation)",
                 font=("Segoe UI", 7, "italic"), bg=C["panel"],
                 fg=C["dim"]).pack(padx=18, anchor="w")

        # ── Boutons ──────────────────────────────────────────────────────────
        tk.Frame(frame, bg=C["panel"], height=12).pack()

        tk.Button(frame, text="  🔍  ESTIMER LE PRIX",
                  font=("Segoe UI", 12, "bold"),
                  bg=C["accent"], fg=C["white"],
                  relief="flat", cursor="hand2",
                  activebackground="#C0121F",
                  activeforeground=C["white"],
                  pady=11,
                  command=self._run_prediction
                  ).pack(fill="x", padx=18, pady=(0, 4))

        btn_row = tk.Frame(frame, bg=C["panel"])
        btn_row.pack(fill="x", padx=18, pady=(0, 4))

        tk.Button(btn_row, text="📊 Marché ville",
                  font=FONTS["small"], bg=C["border"], fg=C["text"],
                  relief="flat", cursor="hand2",
                  command=self._show_market_analysis
                  ).pack(side="left", fill="x", expand=True, padx=(0, 3))

        tk.Button(btn_row, text="🏙️ Villes similaires",
                  font=FONTS["small"], bg=C["border"], fg=C["text"],
                  relief="flat", cursor="hand2",
                  command=self._show_similar_cities
                  ).pack(side="left", fill="x", expand=True)

        tk.Button(frame, text="📈 Importance des facteurs",
                  font=FONTS["small"], bg=C["border"], fg=C["text"],
                  relief="flat", cursor="hand2",
                  command=self._show_feature_importance
                  ).pack(fill="x", padx=18, pady=(0, 18))

    # ── Zone résultats ─────────────────────────────────────────────────────────
    def _build_results_area(self, parent):
        self.results_frame = tk.Frame(parent, bg=C["bg"])
        self.results_frame.pack(fill="both", expand=True)
        self._show_splash()

    def _clear_results(self):
        for w in self.results_frame.winfo_children():
            w.destroy()

    # ── Écran splash ──────────────────────────────────────────────────────────
    def _show_splash(self):
        self._clear_results()
        f = tk.Frame(self.results_frame, bg=C["bg"])
        f.place(relx=0.5, rely=0.44, anchor="center")

        # Logo grand
        c = tk.Canvas(f, width=80, height=80, bg=C["bg"], highlightthickness=0)
        c.pack(pady=(0, 12))
        c.create_oval(4, 4, 76, 76, fill=C["accent"], outline="")
        c.create_text(40, 40, text="🏠", font=("Segoe UI", 28))

        tk.Label(f, text=APP_NAME, font=("Segoe UI", 30, "bold"),
                 bg=C["bg"], fg=C["white"]).pack()
        tk.Label(f, text=APP_SLOGAN, font=("Segoe UI", 10),
                 bg=C["bg"], fg=C["dim"]).pack(pady=(4, 20))

        self.progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(f, variable=self.progress_var, maximum=100,
                        length=360, style="Horizontal.TProgressbar"
                        ).pack()
        self.progress_label = tk.Label(f, text="Initialisation…",
                                       font=FONTS["small"],
                                       bg=C["bg"], fg=C["dim"])
        self.progress_label.pack(pady=6)

    # ── Écran prêt ────────────────────────────────────────────────────────────
    def _show_ready(self):
        self._clear_results()
        f = tk.Frame(self.results_frame, bg=C["bg"])
        f.place(relx=0.5, rely=0.44, anchor="center")

        tk.Label(f, text="✅", font=("Segoe UI", 46),
                 bg=C["bg"], fg=C["green"]).pack(pady=(0, 10))
        tk.Label(f, text="Modèle prêt !",
                 font=("Segoe UI", 22, "bold"),
                 bg=C["bg"], fg=C["text"]).pack()
        tk.Label(f,
                 text=f"R² = {self.engine.r2:.3f}  |  RMSE = {self.engine.rmse:,.0f} TND",
                 font=("Segoe UI", 11), bg=C["bg"], fg=C["dim"]).pack(pady=6)
        tk.Label(f, text=f"{len(self.engine.df_clean):,} annonces · "
                          f"{len(self.engine.city_stats)} villes couvertes",
                 font=FONTS["small"], bg=C["bg"], fg=C["dim"]).pack(pady=2)

        tk.Frame(f, bg=C["border"], height=1, width=320).pack(pady=14)
        tk.Label(f, text="←  Remplissez le formulaire et cliquez  ESTIMER",
                 font=("Segoe UI", 11), bg=C["bg"], fg=C["teal"]).pack()

    # ── Affichage résultats ────────────────────────────────────────────────────
    def _show_results(self, inputs, pred, tips):
        self._clear_results()

        outer = tk.Frame(self.results_frame, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=14, pady=10)

        # ── Rang 1 : 4 cartes métriques ──────────────────────────────────────
        cards = tk.Frame(outer, bg=C["bg"])
        cards.pack(fill="x", pady=(0, 8))
        self._card_prix(cards, pred)
        self._card_ci(cards, pred)
        self._card_marche(cards, pred, inputs)
        self._card_budget(cards, pred, inputs)

        # ── Rang 2 : Score confiance + Villes similaires ──────────────────────
        row2 = tk.Frame(outer, bg=C["bg"])
        row2.pack(fill="x", pady=(0, 8))
        self._card_confidence(row2, pred)
        self._card_similar(row2, inputs)

        # ── Rang 3 : Graphique + Conseils ────────────────────────────────────
        row3 = tk.Frame(outer, bg=C["bg"])
        row3.pack(fill="both", expand=True)
        self._build_chart(row3, pred, inputs)
        self._build_tips_panel(row3, tips)

        # ── Rang 4 : Barre info modèle ────────────────────────────────────────
        info = tk.Frame(outer, bg=C["card2"], pady=5)
        info.pack(fill="x", pady=(6, 0))
        tk.Label(info,
                 text=f"🤖 Random Forest  |  R² = {pred['r2']:.3f}  "
                      f"|  RMSE = {pred['rmse']:,.0f} TND  "
                      f"|  300 arbres  |  Source : Mubawab.tn",
                 font=FONTS["tiny"], bg=C["card2"], fg=C["dim"]).pack()

    # ── Cartes métriques ──────────────────────────────────────────────────────
    def _card_prix(self, parent, pred):
        c = self._make_card(parent)
        tk.Label(c, text="PRIX ESTIMÉ", font=("Segoe UI", 7, "bold"),
                 bg=C["card"], fg=C["dim"]).pack(anchor="w")
        tk.Label(c, text=f"{pred['predicted']:,.0f}",
                 font=("Consolas", 19, "bold"),
                 bg=C["card"], fg=C["accent2"]).pack(anchor="w")
        tk.Label(c, text="TND", font=FONTS["small"],
                 bg=C["card"], fg=C["dim"]).pack(anchor="w")
        tk.Frame(c, bg=C["border"], height=1).pack(fill="x", pady=4)
        tk.Label(c, text=f"≈ {pred['price_per_m2']:,.0f} TND/m²",
                 font=FONTS["small"], bg=C["card"], fg=C["teal"]).pack(anchor="w")

    def _card_ci(self, parent, pred):
        c = self._make_card(parent)
        tk.Label(c, text="INTERVALLE DE CONFIANCE 80%",
                 font=("Segoe UI", 7, "bold"), bg=C["card"], fg=C["dim"]).pack(anchor="w")
        lo = f"{pred['ci_lower']:,.0f}"
        hi = f"{pred['ci_upper']:,.0f}"
        tk.Label(c, text=f"[{lo}", font=("Consolas", 12),
                 bg=C["card"], fg=C["text"]).pack(anchor="w", pady=(4, 0))
        tk.Label(c, text=f" – {hi}]", font=("Consolas", 12),
                 bg=C["card"], fg=C["text"]).pack(anchor="w")
        tk.Label(c, text="TND", font=FONTS["small"],
                 bg=C["card"], fg=C["dim"]).pack(anchor="w")
        tk.Frame(c, bg=C["border"], height=1).pack(fill="x", pady=4)
        tk.Label(c, text=f"Incertitude : ±{pred['std']:,.0f} TND",
                 font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(anchor="w")

    def _card_marche(self, parent, pred, inputs):
        c = self._make_card(parent)
        city = inputs.get("city", "?")
        tk.Label(c, text=f"VS MARCHÉ — {city.upper()}",
                 font=("Segoe UI", 7, "bold"), bg=C["card"], fg=C["dim"]).pack(anchor="w")
        if pred["city_median"]:
            mp = pred["market_delta_pct"]
            if mp > 0.10:
                verdict, col = f"▲ +{mp*100:.0f}% vs médiane", C["red"]
            elif mp < -0.10:
                verdict, col = f"▼ {mp*100:.0f}% vs médiane", C["green"]
            else:
                verdict, col = "= Prix de marché", C["yellow"]
            tk.Label(c, text=verdict, font=("Segoe UI", 10, "bold"),
                     bg=C["card"], fg=col).pack(anchor="w", pady=(6, 2))
            tk.Label(c, text=f"Médiane : {pred['city_median']:,.0f} TND",
                     font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(anchor="w")
            tk.Label(c, text=f"Min/Max : {pred['city_min']:,.0f} – {pred['city_max']:,.0f}",
                     font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(anchor="w")
        else:
            tk.Label(c, text="Données insuffisantes",
                     font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(pady=10)

    def _card_budget(self, parent, pred, inputs):
        c = self._make_card(parent)
        tk.Label(c, text="ADÉQUATION BUDGET",
                 font=("Segoe UI", 7, "bold"), bg=C["card"], fg=C["dim"]).pack(anchor="w")
        budget = float(inputs.get("budget", 0))
        delta  = pred.get("budget_delta")
        if budget > 0 and delta is not None:
            ok     = delta >= 0
            color  = C["green"] if ok else C["red"]
            symbol = "✅" if ok else "⚠️"
            label  = "Budget OK" if ok else "Budget court"
            tk.Label(c, text=f"{symbol}  {label}",
                     font=("Segoe UI", 10, "bold"),
                     bg=C["card"], fg=color).pack(anchor="w", pady=(6, 2))
            tk.Label(c, text=f"Déclaré : {budget:,.0f} TND",
                     font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(anchor="w")
            txt = f"Marge : +{delta:,.0f}" if ok else f"Manque : {abs(delta):,.0f}"
            tk.Label(c, text=f"{txt} TND", font=FONTS["small"],
                     bg=C["card"], fg=color).pack(anchor="w")
        else:
            tk.Label(c, text="Non renseigné",
                     font=FONTS["small"], bg=C["card"], fg=C["dim"]).pack(pady=6)
            tk.Label(c, text="Ajoutez votre budget\npour cette analyse",
                     font=FONTS["tiny"], bg=C["card"], fg=C["dim"],
                     justify="left").pack(anchor="w")

    # ── Score de confiance (gauge) ────────────────────────────────────────────
    def _card_confidence(self, parent, pred):
        c = tk.Frame(parent, bg=C["card2"], padx=14, pady=10)
        c.pack(side="left", fill="both", expand=True, padx=(0, 5))

        tk.Label(c, text="SCORE DE CONFIANCE", font=("Segoe UI", 7, "bold"),
                 bg=C["card2"], fg=C["dim"]).pack(anchor="w")

        conf = pred.get("confidence", 70)
        bar_frame = tk.Frame(c, bg=C["card2"])
        bar_frame.pack(fill="x", pady=(6, 0))

        # Jauge texte
        pct_color = C["green"] if conf >= 75 else C["yellow"] if conf >= 55 else C["red"]
        tk.Label(bar_frame, text=f"{conf}%",
                 font=("Consolas", 18, "bold"),
                 bg=C["card2"], fg=pct_color).pack(side="left")

        label_map = {
            (80, 101): "Très fiable",
            (65,  80): "Fiable",
            (50,  65): "Modéré",
            (0,   50): "Incertain",
        }
        label = next(v for (lo, hi), v in label_map.items() if lo <= conf < hi)
        tk.Label(bar_frame, text=f"  {label}", font=FONTS["small"],
                 bg=C["card2"], fg=pct_color).pack(side="left", pady=(4, 0))

        # Barre visuelle
        gauge = tk.Canvas(c, height=10, bg=C["card2"], highlightthickness=0)
        gauge.pack(fill="x", pady=(4, 0))
        gauge.bind("<Configure>", lambda e, conf=conf, pc=pct_color: (
            gauge.delete("all"),
            gauge.create_rectangle(0, 0, e.width, 10, fill=C["border"], outline=""),
            gauge.create_rectangle(0, 0, int(e.width * conf / 100), 10,
                                   fill=pc, outline="")
        ))
        tk.Label(c, text="Basé sur la variance inter-arbres RF",
                 font=FONTS["tiny"], bg=C["card2"], fg=C["dim"]).pack(anchor="w", pady=(2, 0))

    # ── Villes similaires ─────────────────────────────────────────────────────
    def _card_similar(self, parent, inputs):
        c = tk.Frame(parent, bg=C["card2"], padx=14, pady=10)
        c.pack(side="left", fill="both", expand=True)

        city = inputs.get("city", "")
        tk.Label(c, text=f"ALTERNATIVES À {city.upper()}",
                 font=("Segoe UI", 7, "bold"), bg=C["card2"], fg=C["dim"]).pack(anchor="w")

        similars = self.engine.similar_cities(city, n=3) if self.engine.is_trained else []
        if similars:
            for s in similars:
                row = tk.Frame(c, bg=C["card2"])
                row.pack(fill="x", pady=1)
                tk.Label(row, text=f"• {s['city']}", font=FONTS["small"],
                         bg=C["card2"], fg=C["text"], width=18, anchor="w").pack(side="left")
                tk.Label(row, text=f"{s['median_price']:,.0f} TND",
                         font=("Consolas", 9, "bold"),
                         bg=C["card2"], fg=C["accent2"]).pack(side="left")
                tk.Label(row, text=f"  {s['count']:.0f} ann.",
                         font=FONTS["tiny"], bg=C["card2"], fg=C["dim"]).pack(side="left")
        else:
            tk.Label(c, text="Chargement…", font=FONTS["small"],
                     bg=C["card2"], fg=C["dim"]).pack()

    # ── Graphique ─────────────────────────────────────────────────────────────
    def _build_chart(self, parent, pred, inputs):
        frame = tk.Frame(parent, bg=C["card"])
        frame.pack(side="left", fill="both", expand=True, padx=(0, 6))

        tk.Label(frame, text="Analyse graphique",
                 font=FONTS["h3"], bg=C["card"], fg=C["teal"]
                 ).pack(anchor="w", padx=10, pady=(8, 2))

        city   = inputs.get("city", "?")
        budget = float(inputs.get("budget", 0))

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6), facecolor=C["card"])
        for ax in axes:
            ax.set_facecolor(C["card"])

        # ── Graphe 1 : Estimation vs marché ──────────────────────────────────
        ax1 = axes[0]
        vals     = [pred["predicted"] / 1000]
        ci_lo    = [(pred["predicted"] - pred["ci_lower"]) / 1000]
        ci_hi    = [(pred["ci_upper"] - pred["predicted"]) / 1000]

        ax1.barh([0], vals, color=C["accent2"], height=0.45,
                 xerr=[ci_lo, ci_hi],
                 error_kw={"ecolor": C["text"], "capsize": 5, "elinewidth": 1.8},
                 label="Estimation (CI 80%)")
        if pred["city_median"]:
            ax1.axvline(pred["city_median"] / 1000, color=C["green"],
                        lw=2, ls="--", label=f"Médiane {city}")
        if budget > 0:
            ax1.axvline(budget / 1000, color=C["yellow"],
                        lw=1.5, ls=":", label="Budget")

        ax1.set_yticks([0]); ax1.set_yticklabels([""])
        ax1.set_xlabel("Prix (k TND)", color=C["text"], fontsize=8)
        ax1.set_title(f"Estimation vs Marché", color=C["text"], fontsize=9, pad=6)
        leg1 = ax1.legend(fontsize=7, framealpha=0.2, labelcolor=C["text"])
        leg1.get_frame().set_facecolor(C["card"])

        # ── Graphe 2 : Distribution des prix de la ville ───────────────────
        ax2 = axes[1]
        if self.engine.df_clean is not None:
            city_prices = self.engine.df_clean[
                self.engine.df_clean["city"] == city]["price"] / 1000
            if len(city_prices) >= 5:
                ax2.hist(city_prices, bins=25, color=C["teal"],
                         alpha=0.75, edgecolor=C["bg"], linewidth=0.4)
                ax2.axvline(pred["predicted"] / 1000, color=C["accent2"],
                            lw=2, ls="-", label="Votre bien")
                if pred["city_median"]:
                    ax2.axvline(pred["city_median"] / 1000, color=C["green"],
                                lw=1.5, ls="--", label="Médiane")
                ax2.set_xlabel("Prix (k TND)", color=C["text"], fontsize=8)
                ax2.set_ylabel("Annonces", color=C["text"], fontsize=8)
                ax2.set_title(f"Distribution {city}", color=C["text"], fontsize=9, pad=6)
                leg2 = ax2.legend(fontsize=7, framealpha=0.2, labelcolor=C["text"])
                leg2.get_frame().set_facecolor(C["card"])
            else:
                ax2.text(0.5, 0.5, "Données insuffisantes",
                         ha="center", va="center", color=C["dim"],
                         fontsize=9, transform=ax2.transAxes)

        for ax in axes:
            ax.tick_params(colors=C["dim"], labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for sp in ["bottom", "left"]:
                ax.spines[sp].set_color(C["border"])

        fig.tight_layout(pad=1.4)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=(0, 5))
        plt.close(fig)

    # ── Panneau conseils ──────────────────────────────────────────────────────
    def _build_tips_panel(self, parent, tips):
        t = tk.Frame(parent, bg=C["card"], width=295)
        t.pack(side="left", fill="y")
        t.pack_propagate(False)

        hdr = tk.Frame(t, bg=C["card"])
        hdr.pack(fill="x", padx=10, pady=(10, 0))
        tk.Label(hdr, text="💡 Conseils personnalisés",
                 font=FONTS["h3"], bg=C["card"], fg=C["teal"]).pack(side="left")
        tk.Label(hdr, text=f"{len(tips)} conseil(s)",
                 font=FONTS["tiny"], bg=C["card"], fg=C["dim"]).pack(side="right")

        tk.Frame(t, bg=C["teal"], height=1).pack(fill="x", padx=10, pady=(4, 8))

        tip_canvas = tk.Canvas(t, bg=C["card"], highlightthickness=0)
        vsb = ttk.Scrollbar(t, orient="vertical", command=tip_canvas.yview)
        inner = tk.Frame(tip_canvas, bg=C["card"])
        inner.bind("<Configure>", lambda e: tip_canvas.configure(
            scrollregion=tip_canvas.bbox("all")))
        tip_canvas.create_window((0, 0), window=inner, anchor="nw")
        tip_canvas.configure(yscrollcommand=vsb.set)
        tip_canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        for title, desc in tips:
            card = tk.Frame(inner, bg=C["card2"], pady=6, padx=8)
            card.pack(fill="x", padx=8, pady=3)
            tk.Label(card, text=title, font=("Segoe UI", 9, "bold"),
                     bg=C["card2"], fg=C["text"],
                     wraplength=255, justify="left").pack(anchor="w")
            tk.Label(card, text=desc, font=FONTS["tiny"],
                     bg=C["card2"], fg=C["dim"],
                     wraplength=255, justify="left").pack(anchor="w", pady=(2, 0))

    # ── Popup analyse de marché ───────────────────────────────────────────────
    def _show_market_analysis(self):
        if not self.engine.is_trained:
            messagebox.showinfo("Info", "Modèle non prêt.")
            return
        city = self.form_vars["city"].get()
        df   = self.engine.df_clean
        data = df[df["city"] == city]["price"]
        if len(data) < 3:
            messagebox.showinfo("Info", f"Pas assez de données pour '{city}'.")
            return

        win = tk.Toplevel(self)
        win.title(f"Analyse marché — {city}")
        win.geometry("860x560")
        win.configure(bg=C["bg"])

        fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor=C["bg"])
        for ax in axes: ax.set_facecolor(C["card"])

        # Distribution prix
        axes[0].hist(data/1000, bins=30, color=C["teal"], edgecolor=C["bg"], lw=0.4)
        axes[0].axvline(data.median()/1000, color=C["accent2"], ls="--", lw=2)
        axes[0].set_title(f"Distribution prix\n{city}", color=C["text"])
        axes[0].set_xlabel("Prix (k TND)", color=C["text"])

        # Prix par m²
        ppm2 = df[df["city"] == city]["price_per_m2"].dropna()
        axes[1].hist(ppm2, bins=25, color=C["green"], edgecolor=C["bg"], lw=0.4)
        axes[1].axvline(ppm2.median(), color=C["yellow"], ls="--", lw=2)
        axes[1].set_title(f"Prix au m²\n{city}", color=C["text"])
        axes[1].set_xlabel("TND/m²", color=C["text"])

        # Surface vs Prix (scatter)
        surf = df[df["city"] == city]["surface"]
        axes[2].scatter(surf, data/1000, alpha=0.35, s=12, color=C["accent2"])
        axes[2].set_title(f"Surface vs Prix\n{city}", color=C["text"])
        axes[2].set_xlabel("Surface (m²)", color=C["text"])
        axes[2].set_ylabel("Prix (k TND)", color=C["text"])

        for ax in axes:
            ax.tick_params(colors=C["dim"], labelsize=8)
            for sp in ax.spines.values(): sp.set_color(C["border"])

        fig.tight_layout(pad=2)
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(
            fill="both", expand=True, padx=8, pady=8)

        # Stats texte
        sf = tk.Frame(win, bg=C["card2"])
        sf.pack(fill="x", padx=8, pady=(0, 8))
        stats = (f"  {city}  |  {len(data)} annonces  |  "
                 f"Min: {data.min():,.0f}  |  Médiane: {data.median():,.0f}  |  "
                 f"Moy: {data.mean():,.0f}  |  Max: {data.max():,.0f} TND  |  "
                 f"Médiane/m²: {ppm2.median():,.0f} TND")
        tk.Label(sf, text=stats, font=FONTS["small"],
                 bg=C["card2"], fg=C["dim"]).pack(pady=5)
        plt.close(fig)

    # ── Popup villes similaires ───────────────────────────────────────────────
    def _show_similar_cities(self):
        if not self.engine.is_trained:
            messagebox.showinfo("Info", "Modèle non prêt.")
            return
        city = self.form_vars["city"].get()
        similars = self.engine.similar_cities(city, n=8)
        if not similars:
            messagebox.showinfo("Info", f"Pas de données pour '{city}'.")
            return

        win = tk.Toplevel(self)
        win.title(f"Villes similaires à {city}")
        win.geometry("700x480")
        win.configure(bg=C["bg"])

        tk.Label(win, text=f"Villes avec des prix similaires à {city}",
                 font=FONTS["h2"], bg=C["bg"], fg=C["teal"]).pack(pady=(14, 4))

        fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=C["bg"])
        ax.set_facecolor(C["card"])
        cities  = [s["city"] for s in similars]
        medians = [s["median_price"]/1000 for s in similars]
        colors  = [C["accent"] if c == city else C["teal"] for c in cities]

        bars = ax.barh(cities[::-1], medians[::-1], color=colors[::-1], height=0.6)
        for bar, m in zip(bars, medians[::-1]):
            ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                    f"{m:.0f}k", va="center", fontsize=8, color=C["text"])

        ax.set_xlabel("Prix médian (k TND)", color=C["text"])
        ax.tick_params(colors=C["text"], labelsize=9)
        for sp in ax.spines.values(): sp.set_color(C["border"])
        fig.tight_layout(pad=1.5)

        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(
            fill="both", expand=True, padx=8, pady=8)
        plt.close(fig)

    # ── Popup Feature Importance ──────────────────────────────────────────────
    def _show_feature_importance(self):
        if not self.engine.is_trained:
            messagebox.showinfo("Info", "Modèle non prêt.")
            return

        fi  = self.engine.feature_importance(top_n=12)
        win = tk.Toplevel(self)
        win.title("Facteurs influençant les prix")
        win.geometry("700x480")
        win.configure(bg=C["bg"])

        tk.Label(win, text="Importance des facteurs (Random Forest MDI)",
                 font=FONTS["h2"], bg=C["bg"], fg=C["teal"]).pack(pady=(14, 4))

        fig, ax = plt.subplots(figsize=(9, 5), facecolor=C["bg"])
        ax.set_facecolor(C["card"])
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))[::-1]
        ax.barh(fi["feature"][::-1], fi["imp"][::-1], color=colors, height=0.7)
        ax.set_xlabel("Importance (MDI)", color=C["text"])
        ax.tick_params(colors=C["text"], labelsize=8)
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("Top 12 facteurs — plus la barre est longue, plus le facteur impacte le prix",
                     color=C["dim"], fontsize=8)
        fig.tight_layout(pad=1.5)

        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(
            fill="both", expand=True, padx=8, pady=8)
        plt.close(fig)

    # ── Historique ────────────────────────────────────────────────────────────
    def _show_history(self):
        win = tk.Toplevel(self)
        win.title("Historique des estimations")
        win.geometry("780x440")
        win.configure(bg=C["bg"])

        tk.Label(win, text="Historique de la session",
                 font=FONTS["h2"], bg=C["bg"], fg=C["teal"]).pack(pady=(14, 4))

        if not self.history:
            tk.Label(win, text="Aucune estimation effectuée dans cette session.",
                     font=FONTS["body"], bg=C["bg"], fg=C["dim"]).pack(pady=20)
            return

        cols  = ("Heure", "Ville", "Surface", "Pièces", "Prix estimé", "CI 80%", "Confiance")
        tree  = ttk.Treeview(win, columns=cols, show="headings", height=12)
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=105, anchor="center")

        style = ttk.Style()
        style.configure("Treeview",
                         background=C["card"], foreground=C["text"],
                         fieldbackground=C["card"], rowheight=24)
        style.configure("Treeview.Heading",
                         background=C["card2"], foreground=C["teal"])

        for entry in reversed(self.history):
            tree.insert("", "end", values=entry)

        tree.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    # ── Export CSV ────────────────────────────────────────────────────────────
    def _export_csv(self):
        if not self.history:
            messagebox.showinfo("Export", "Aucune estimation à exporter.")
            return
        path = filedialog.asksaveasfilename(
            title="Sauvegarder les estimations",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Tous", "*.*")],
            initialfile="tuniestate_estimations.csv",
        )
        if not path: return
        headers = ("Heure", "Ville", "Surface", "Pièces", "Prix estimé",
                   "CI bas", "CI haut", "Confiance", "RMSE", "R2")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for entry in self.history:
                w.writerow(entry)
        messagebox.showinfo("Export réussi", f"Fichier sauvegardé :\n{path}")

    # ── Logique principale ────────────────────────────────────────────────────
    def _run_prediction(self):
        if not self.engine.is_trained:
            messagebox.showinfo("Patientez", "Modèle en cours de chargement…")
            return
        try:
            inputs = {k: v.get() for k, v in self.form_vars.items()}
            for key in ("surface", "rooms", "bedrooms", "bathrooms",
                        "etage_num", "equipment_score"):
                inputs[key] = float(inputs[key])
            inputs["budget"] = float(inputs.get("budget", 0) or 0)

            city_row = self.engine.city_stats[
                self.engine.city_stats["city"] == inputs["city"]]
            if len(city_row):
                inputs["latitude"]  = float(city_row["lat"].values[0])
                inputs["longitude"] = float(city_row["lon"].values[0])
            else:
                inputs["latitude"]  = 36.8
                inputs["longitude"] = 10.18

        except ValueError as e:
            messagebox.showerror("Erreur de saisie",
                                 f"Vérifiez les valeurs numériques.\n{e}")
            return

        try:
            pred = self.engine.predict(inputs)
            tips = TuniAdvisor.generate(inputs, pred)
            self._show_results(inputs, pred, tips)

            # Sauvegarde dans l'historique
            now = datetime.datetime.now().strftime("%H:%M:%S")
            self.history.append((
                now,
                inputs["city"],
                f"{inputs['surface']:.0f} m²",
                f"{inputs['rooms']:.0f}",
                f"{pred['predicted']:,.0f} TND",
                f"[{pred['ci_lower']:,.0f} – {pred['ci_upper']:,.0f}]",
                f"{pred['confidence']}%",
            ))

            self._set_status(
                f"✅ {inputs['city']} | {inputs['surface']:.0f} m² | "
                f"{pred['predicted']:,.0f} TND | Confiance {pred['confidence']}%"
            )
        except Exception as e:
            messagebox.showerror("Erreur", str(e))

    # ── Chargement modèle ─────────────────────────────────────────────────────
    def _start_loading(self):
        def _load():
            try:
                self.engine.load_and_clean(DATA_PATH, self._progress_cb)
                self.engine.train(self._progress_cb)
                self.after(100, self._show_ready)
                self.after(100, lambda: self.model_indicator.configure(
                    text=f"✅ R²={self.engine.r2:.3f}  RMSE={self.engine.rmse/1000:.0f}k",
                    fg=C["green"]))
                self.after(100, lambda: self._set_status(
                    f"✅ Modèle prêt — R² = {self.engine.r2:.3f} "
                    f"| RMSE = {self.engine.rmse:,.0f} TND "
                    f"| {len(self.engine.df_clean):,} annonces"))
            except FileNotFoundError:
                self.after(100, self._ask_for_file)
            except Exception as e:
                self.after(100, lambda: messagebox.showerror("Erreur", str(e)))

        threading.Thread(target=_load, daemon=True).start()

    def _progress_cb(self, msg, pct):
        def _u():
            if hasattr(self, "progress_var"):   self.progress_var.set(pct)
            if hasattr(self, "progress_label"): self.progress_label.configure(text=msg)
        self.after(0, _u)

    def _ask_for_file(self):
        messagebox.showwarning("Fichier introuvable",
                               f"CSV non trouvé :\n{DATA_PATH}\n"
                               "Sélectionnez le fichier manuellement.")
        self._change_file()

    def _change_file(self):
        path = filedialog.askopenfilename(
            title="Sélectionner le CSV Mubawab",
            filetypes=[("CSV", "*.csv"), ("Tous", "*.*")])
        if path:
            global DATA_PATH
            DATA_PATH = path
            self.engine = TuniEstateEngine()
            self._show_splash()
            self.after(200, self._start_loading)

    # ── Helpers UI ────────────────────────────────────────────────────────────
    def _make_card(self, parent):
        c = tk.Frame(parent, bg=C["card"], padx=13, pady=10)
        c.pack(side="left", expand=True, fill="both", padx=(0, 5))
        return c

    def _build_status_bar(self):
        bar = tk.Frame(self, bg=C["border"], height=22)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status_var = tk.StringVar(value="Chargement en cours…")
        tk.Label(bar, textvariable=self.status_var,
                 font=("Segoe UI", 8), bg=C["border"],
                 fg=C["dim"]).pack(side="left", padx=10, pady=3)
        tk.Label(bar, text=f"{APP_NAME} {APP_VERSION}",
                 font=("Segoe UI", 8), bg=C["border"],
                 fg=C["dim"]).pack(side="right", padx=10)

    def _set_status(self, msg):
        if hasattr(self, "status_var"):
            self.status_var.set(msg)


# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    app = TuniEstateApp()
    app.mainloop()
