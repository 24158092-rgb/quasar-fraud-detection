# QUASAR: Synthetic Data Quality Control for Fraud Detection

Fraud is rare, so a classifier sees very few examples of it. Synthetic data can add more, but not every generated row is useful. QUASAR filters CTGAN output before using it for training.

**Status:** Phase 1, early research. Results come from a single data split.

## How it works

1. CTGAN generates candidate fraud rows.
2. Each row is scored on fidelity (closeness to real fraud), rarity and usefulness to the classifier.
3. Low-scoring rows are rejected or repaired.
4. Score weights and the percentile-based threshold update each round.
5. XGBoost is trained on the real data plus the accepted rows.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle. After removing duplicates: 283,726 transactions, 0.17% fraud. Split 70/15/15 into train, validation and test.

## Test results

| Method | F1 | Recall | ROC-AUC |
|---|---|---|---|
| QUASAR (tuned) | 0.840 | 0.775 | 0.969 |
| Plain CTGAN | 0.828 | 0.746 | 0.955 |
| No synthetic data | 0.816 | 0.718 | 0.924 |
| SMOTE | 0.792 | 0.803 | 0.966 |
| ADASYN | 0.789 | 0.817 | 0.964 |

## Limitations

- QUASAR's lead over plain CTGAN is small. The test set has only 71 fraud cases.
- Across 10 seeds on validation, mean F1 was 0.820 for QUASAR and 0.799 for CTGAN (Wilcoxon p = 0.078, not significant).
- No ablation showed a significant benefit from any single component.
- Over four generations of retraining on synthetic data, QUASAR drifted further from the real data than CTGAN.
- The pipeline was revised after seeing earlier test results on another split of this data, so this test set is not fully untouched.

## How to run

```bash
pip install numpy pandas scipy scikit-learn xgboost imbalanced-learn ctgan torch matplotlib jupyter
```

1. Download `creditcard.csv` and place it beside the notebook.
2. Open `quasar_phase1_v2.ipynb`.
3. Restart the kernel and run all cells.

## Next steps

Repeat the evaluation on more data splits.
