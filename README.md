# Credit Default Model

**Predicting loan default on the German Credit dataset with a Monte Carlo Tree Search engine that automatically engineers credit-risk features, evaluated rigorously with nested cross-validation.** That evaluation caught a false improvement a single train/test split had reported.

[![CI](https://github.com/asamuel443/credit_default_model/actions/workflows/ci.yml/badge.svg)](https://github.com/asamuel443/credit_default_model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776ab)
![XGBoost](https://img.shields.io/badge/XGBoost-scikit--learn-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Results

Held-out AUC from **nested cross-validation** (5 folds × 3 repeats = 15 splits). MCTS searches for features using only each split's training data; every model is scored on the same held-out loans.

| Model | Held-out AUC | Gain from MCTS features | Splits improved |
|---|---|---|---|
| Logistic regression | 0.781 ± 0.031 | | |
| Logistic regression + MCTS | 0.780 ± 0.033 | −0.0002 (± 0.0008 s.e.) | 6 / 15 |
| **XGBoost** | **0.791 ± 0.034** | | |
| XGBoost + MCTS | 0.791 ± 0.030 | −0.0008 (± 0.0027 s.e.) | 7 / 15 |

**What this shows:**

- **MCTS feature search doesn't help on this dataset.** Gains are within noise for both models, and it improved fewer than half the splits.
- **Its own scores were optimistic.** MCTS rates each feature set by cross-validated AUC, then keeps the best of many. That best score overstated held-out AUC by 0.003–0.005. This selection bias is exactly what a single train/test split hides: the original 80/20 split reported a **+0.0135** gain.
- **That earlier "gain" couldn't have been real.** MCTS had picked `log1p(installment_commitment)`. Trees split on the order of values, not their scale, so a monotonic transform of one column gives XGBoost nothing new. A test in `tests/` checks that predictions are identical either way. The search for XGBoost now only considers interactions (ratios and products), which can add information.
- **XGBoost edges out logistic regression** by about 0.01 AUC, though both sit within each other's split-to-split spread.

The most frequently chosen features were credit amount relative to loan duration (`duration_over_credit_amount`) and loan duration relative to age (`duration_over_age`). They're sensible ideas, but the models already capture them from the raw columns.

## How MCTS feature search works

`mcts_features.py` treats feature engineering as a search over subsets of candidate features:

1. **Candidates:** for each numeric column, `log1p`, `sqrt` and `square` (linear models only), and for each pair, a ratio and a product.
2. **Tree:** each node is a set of chosen candidates. Children only add a candidate with a higher index than the last one added, so every subset is reachable by exactly one path and no work is wasted on reorderings.
3. **Selection:** UCB1 balances exploiting promising subsets against exploring new ones.
4. **Evaluation:** a subset's reward is the cross-validated AUC of the model trained with those extra features. Results are cached, since evaluation is the expensive step, so there are no random rollouts.
5. **Result:** the subset with the best average reward, up to 4 features.

Candidate transforms are fit on training data only (for example, `log1p` shifts by the training minimum), so nothing leaks from test data.

## Run it

```bash
pip install -r requirements.txt
python train.py               # logistic regression baseline, single split
python train_xgboost_mcts.py  # XGBoost + MCTS, single split (the original experiment)
python evaluate.py --json     # nested cross-validation behind the table above (~4 min)
pytest                        # tests
```

The dataset (1,000 loans, 20 features, 30% defaults) is downloaded from [OpenML](https://www.openml.org/d/31) on first run.

## Project structure

```
train.py                 data loading and the logistic regression pipeline
xgboost_model.py         XGBoost pipeline (one-hot categoricals, raw numerics)
mcts_features.py         candidate features and the MCTS search
train_xgboost_mcts.py    single-split experiment
evaluate.py              nested cross-validation comparison
results.json             output of the last evaluate.py run
tests/                   candidate generation, search mechanics, tree invariance to monotonic transforms
```

## Next steps

- **Counterfactual stress testing:** how predicted default risk shifts if, say, loan amounts rise 20% or applicants' employment length falls, and whether each model responds sensibly.
- **A larger dataset**, such as the Home Credit or Lending Club data, where interaction features have more room to help and evaluation noise is smaller.
- **Cost-sensitive evaluation:** in credit, approving a bad loan costs far more than rejecting a good one, so a cost-weighted metric matters as much as AUC.

## License

[MIT](LICENSE). The German Credit dataset is from the UCI Machine Learning Repository via OpenML.
