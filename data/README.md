# Data

| File | Rows | Description |
|---|---|---|
| `listings_clean.csv` | 22,324 | Real estate listings scraped in February 2026 from Mubawab, Tayara, Tecnocasa and RE/MAX. Used to train the price model. |
| `governorate_quarterly_2015_2025.csv` | 1,056 | Quarterly panel for the 24 governorates (Q1 2015 → Q4 2025). Used by the SARIMA forecasts, the map and the recommender. |

Both files use `;` as separator and UTF-8 encoding.

## `listings_clean.csv`

This is an anonymised extract of the raw scraped export. Titles, descriptions,
listing URLs, listing IDs and the `extras` blob were removed, because some
contained seller phone numbers. GPS coordinates are rounded to 3 decimals
(about 100 m). Rebuild it from the raw export with:

```bash
python scripts/prepare_listings.py path/to/all_sources_processed_FINAL.csv
```

| Column | Description |
|---|---|
| `source` | `mubawab`, `tayara`, `tecnocasa`, `remax` |
| `transaction_type` | `vente` (sale) or `location` (rent) |
| `property_type` | Property category as published |
| `price_value` | Asking price in TND |
| `surface_m2` | Surface in m² |
| `bedrooms`, `bathrooms` | Room counts (may be missing) |
| `city`, `district`, `region` | Location as published |
| `latitude`, `longitude` | Rounded coordinates |
| `scraped_at` | Scraping date (YYYY-MM-DD) |

The model keeps sale listings between 47,000 and 4,500,000 TND and between 20 and
800 m², which leaves 8,673 rows.

## `governorate_quarterly_2015_2025.csv`

| Column group | Columns |
|---|---|
| Keys | `DATE_TRIM`, `ANNEE`, `TRIMESTRE`, `GOUVERNORAT`, `REGION_INS`, `CODE_GOV` |
| Prices (TND/m²) | `PRIX_M2_MEDIAN`, `PRIX_M2_APPT`, `PRIX_M2_MAISON`, `PRIX_M2_TERRAIN` |
| Price index | `IPIM_NATIONAL`, `IPIM_REGIONAL` (INS real estate price index, base 100) |
| Engineered | `*_LAG1`, `*_LAG4`, `*_VAR_QOQ`, `*_VAR_YOY` |
| Macro | `TAUX_DIRECTEUR_BCT` (policy rate), `IPC_MATERIAUX_CONSTR` (construction cost index), `TAUX_INFLATION`, `POPULATION` |
| Flags | `LITTORAL` (coastal), `TOURISTIQUE`, `GAP_INTERPOLE` (1 = interpolated quarter), `SOURCE_PRIX` |
| Stock market | `BVMT_CLOTURE_MOY`, `BVMT_VOLUME_TOT`, `BVMT_CAPITAUX_TOT`, `BVMT_NB_SEANCES` (Tunis Stock Exchange) |

No public transaction-level price history exists for Tunisia. Governorate prices
are therefore **estimates**: they are anchored on current listing prices and
projected backwards with the INS regional price index and macro signals
(`SOURCE_PRIX = marche_estime`). 192 of the 1,056 quarters are interpolated
(`GAP_INTERPOLE = 1`). Read the forecasts as trend indicators, not as transaction prices.

## Not versioned

The raw scraped exports and the BVMT daily quotation files (several hundred MB)
are not in the repository. Put them under `data/raw/`, which is git-ignored.
