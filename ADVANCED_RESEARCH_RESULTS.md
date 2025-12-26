# Advanced Imputation Research Results

## Performance Metrics

| Algorithm            |   Accuracy |   F1-Score |   ROC-AUC |
|:---------------------|-----------:|-----------:|----------:|
| Median               |   0.748918 |   0.60274  |  0.817366 |
| Optimized KNN (k=9)  |   0.74026  |   0.61039  |  0.825638 |
| MICE (Linear)        |   0.753247 |   0.606897 |  0.828436 |
| MissForest (RF)      |   0.722944 |   0.567568 |  0.831605 |
| MissForest + XGBoost |   0.722944 |   0.6      |  0.793251 |

## Key Observations
- **Best Algorithm**: MissForest (RF)
- **ROC-AUC Boost**: 0.0142
