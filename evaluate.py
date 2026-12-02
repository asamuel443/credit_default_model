"""
Honest comparison with nested cross-validation.

A single 80/20 split leaves 200 test loans, too few to tell apart models whose AUCs differ by
about 0.01. Here the data is split into 5 stratified folds, 3 times over (15 outer splits).
In each split, MCTS searches for features using only the outer training data (with its own
inner cross-validation), and every model is scored on the same held-out outer fold.

Reported per model: mean and spread of held-out AUC, the paired difference from its baseline,
how many of the 15 splits it won, and, for MCTS, how optimistic its own search score was.

Run: python evaluate.py   (about 3 minutes)
"""

import json
import sys
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from mcts_features import augment, build_candidates, search
from train import build_model as build_logistic_pipeline
from train import load_data
from xgboost_model import build_xgboost_pipeline

N_SPLITS, N_REPEATS, SEED = 5, 3, 42


@dataclass
class Result:
    name: str
    aucs: list = field(default_factory=list)
    search_aucs: list = field(default_factory=list)  # MCTS's own (inner CV) estimate
    selected: list = field(default_factory=list)


def fit_score(build, X_train, y_train, X_test, y_test):
    model = build(X_train)
    model.fit(X_train, y_train)
    return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])


def run(n_splits=N_SPLITS, n_repeats=N_REPEATS, iterations=40, verbose=True):
    X, y = load_data()
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    setups = {
        # name: (model builder, search over unary transforms too?)
        "Logistic regression": (build_logistic_pipeline, None),
        "Logistic regression + MCTS": (build_logistic_pipeline, True),
        "XGBoost": (build_xgboost_pipeline, None),
        "XGBoost + MCTS": (build_xgboost_pipeline, False),
    }
    results = {name: Result(name) for name in setups}

    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    for i, (train_idx, test_idx) in enumerate(folds.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for name, (build, unary) in setups.items():
            res = results[name]
            if unary is None:
                res.aucs.append(fit_score(build, X_train, y_train, X_test, y_test))
                continue
            # Candidates are built from training data only (e.g. log1p uses the training minimum).
            candidates = build_candidates(X_train, numeric_cols, unary=unary)
            selected, search_auc, _ = search(
                X_train, y_train, candidates, iterations=iterations, seed=SEED + i, build_model=build
            )
            res.search_aucs.append(search_auc)
            res.selected.append([candidates[j][0] for j in selected])
            res.aucs.append(fit_score(
                build, augment(X_train, candidates, selected), y_train,
                augment(X_test, candidates, selected), y_test,
            ))
        if verbose:
            print(f"split {i:2d}/{n_splits * n_repeats}: " + "  ".join(
                f"{name.split()[0][:3]}{'+M' if 'MCTS' in name else '  '} {r.aucs[-1]:.3f}" for name, r in results.items()
            ), flush=True)
    return results


def summarize(results):
    baseline_of = {"Logistic regression + MCTS": "Logistic regression", "XGBoost + MCTS": "XGBoost"}
    rows = []
    for name, r in results.items():
        aucs = np.array(r.aucs)
        row = {"model": name, "auc_mean": aucs.mean(), "auc_std": aucs.std(ddof=1)}
        if name in baseline_of:
            base = np.array(results[baseline_of[name]].aucs)
            diff = aucs - base
            row.update(
                gain_mean=diff.mean(),
                gain_se=diff.std(ddof=1) / np.sqrt(len(diff)),
                wins=int((diff > 0).sum()),
                splits=len(diff),
                search_optimism=float(np.mean(np.array(r.search_aucs) - aucs)),
                no_feature_chosen=sum(1 for s in r.selected if not s),
            )
        rows.append(row)
    return rows


def main():
    results = run()
    rows = summarize(results)
    print(f"\nHeld-out AUC over {N_SPLITS}-fold x {N_REPEATS} nested cross-validation:\n")
    for row in rows:
        line = f"  {row['model']:28s} {row['auc_mean']:.4f} ± {row['auc_std']:.4f}"
        if "gain_mean" in row:
            line += (f"   gain {row['gain_mean']:+.4f} (±{row['gain_se']:.4f} s.e.), better in {row['wins']}/{row['splits']} splits,"
                     f" search optimism {row['search_optimism']:+.4f}")
        print(line)
    for name in ("Logistic regression + MCTS", "XGBoost + MCTS"):
        picks = [", ".join(s) or "(none)" for s in results[name].selected]
        print(f"\n  {name} picked: " + "; ".join(picks[:5]) + (" ..." if len(picks) > 5 else ""))
    if "--json" in sys.argv:
        with open("results.json", "w") as f:
            json.dump({"rows": rows, "selected": {n: r.selected for n, r in results.items() if r.selected}}, f, indent=2)


if __name__ == "__main__":
    main()
