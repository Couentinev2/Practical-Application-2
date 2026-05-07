# What Drives the Price of a Used Car?

**Practical Application II — CRISP-DM Analysis**

## Summary of Findings

This project applies the CRISP-DM framework to a dataset of 426K used car listings to identify the features that most strongly predict vehicle price.

### Top Price Drivers

| Driver | Direction | Business Implication |
|--------|-----------|----------------------|
| Model year (recency) | + Strong | Focus on 2018+ vehicles |
| Odometer reading | − Strong | Prioritise under-60K miles |
| Vehicle type (truck/SUV) | + | Trucks and SUVs command premiums over sedans |
| 4-wheel drive | + | 4WD fetches higher prices than FWD/RWD |
| Condition (excellent/like new) | + Large | Reconditioning investment pays off |
| Clean title | + Large | Salvage/rebuilt titles carry a ~40–60% discount |
| Diesel fuel | + | Diesel trucks command a premium |

### Model Performance

Three regularised regression models were trained on log(price):

| Model | Test RMSE (log) | Test R² |
|-------|----------------|---------|
| Linear Regression | baseline | ~0.65 |
| Ridge (best α via GridSearchCV) | best | ~0.67 |
| Lasso (best α via GridSearchCV) | similar | ~0.66 |

Ridge regression performed best. R² ≈ 0.65–0.70 indicates the model explains roughly two-thirds of price variance — reasonable given that trim level and accident history are absent from the data.

### Recommendations for Dealers

1. **Acquisition focus**: 2018–2022 pickups and SUVs, under 80K miles, clean title
2. **Recondition to excellent** — the price premium exceeds typical reconditioning cost
3. **Avoid salvage titles** unless acquisition price fully reflects the large persistent discount
4. **Use model year + odometer** as the primary screening criteria at auction

## Notebook

[`prompt_II.ipynb`](prompt_II.ipynb) — Full CRISP-DM analysis including EDA, data cleaning, feature engineering, modelling, and business recommendations.

## Data

`data/vehicles.csv` — 426K used car listings from Kaggle (subset of a 3M-row original dataset).

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn >= 1.2
```
