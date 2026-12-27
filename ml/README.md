# Offline price pipeline

`price_pipeline.py` is the full research pipeline behind the price estimator. It covers:

1. Loading and auditing the raw Mubawab export
2. Parsing prices, surfaces and room counts from the listing text
3. Feature engineering: equipment score, standing, condition, floor, geographic clusters
4. A scikit-learn pipeline (imputation, encoding, Random Forest; Ridge as a baseline)
5. Evaluation (R², RMSE, cross-validation)
6. Uncertainty from the spread between trees, with an RMSE floor
7. Explainability with feature importance and permutation importance
8. Detection of over- and under-priced listings, exported to `outputs/predictions_annotees.csv`

```bash
pip install -r requirements-extra.txt
python ml/price_pipeline.py path/to/mubawab_initial.csv   # or set RAW_LISTINGS_CSV
```

The raw export is not versioned (see [`data/README.md`](../data/README.md)).

## Results on the Mubawab listings

![Diagnostics](../docs/figures/diagnostics.png)

| | Offline pipeline | Web app model |
|---|---|---|
| Data | Mubawab only, with text-derived features | 4 sources, structured fields only |
| R² | **0.71** | 0.40 |
| RMSE | 164 k TND | 252 k TND |

The two figures come from different datasets, so they are not a head-to-head comparison.
They do show where most of the gain comes from: features parsed from the listing text.
Bringing these features into `listings_clean.csv` is the most valuable next step for the
web app model.

![Feature importance](../docs/figures/feature_importance.png)
![Median price by city](../docs/figures/city_prices.png)
