"""
Build the public, anonymised listings dataset used by the web app.

The raw scraped export (`all_sources_processed_FINAL.csv`, ~35 MB) contains
free-text titles, descriptions, URLs and seller phone numbers. None of that is
needed by the price model, and it should not be published. This script keeps
only the structured columns the model uses and writes `data/listings_clean.csv`.

Usage:
    python scripts/prepare_listings.py path/to/all_sources_processed_FINAL.csv
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "listings_clean.csv"

KEEP = [
    "source", "transaction_type", "property_type",
    "price_value", "surface_m2", "bedrooms", "bathrooms",
    "city", "district", "region", "latitude", "longitude", "scraped_at",
]


def main(src: str) -> None:
    raw = pd.read_csv(src, sep=";", encoding="utf-8", encoding_errors="replace",
                      usecols=lambda c: c in KEEP, low_memory=False)
    df = raw[KEEP].copy()

    for col in ["price_value", "surface_m2", "bedrooms", "bathrooms", "latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["city", "district", "region"]:
        df[col] = df[col].astype("string").str.strip()
        df.loc[df[col].str.lower().isin(["unknown", "nan", ""]), col] = pd.NA

    df = df.dropna(subset=["price_value", "surface_m2"])
    df["latitude"] = df["latitude"].round(3)    # ~100 m precision, enough for city-level features
    df["longitude"] = df["longitude"].round(3)
    df["scraped_at"] = df["scraped_at"].astype("string").str[:10]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, sep=";", index=False, encoding="utf-8")
    print(f"{len(raw):,} raw rows -> {len(df):,} rows written to {OUT.relative_to(ROOT)}")
    print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
