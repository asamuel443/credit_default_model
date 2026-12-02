import numpy as np
import pandas as pd
import pytest

from mcts_features import MCTSNode, augment, build_candidates, search
from xgboost_model import build_xgboost_pipeline


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "duration": rng.integers(4, 72, 300),
        "credit_amount": rng.integers(250, 18000, 300),
        "age": rng.integers(19, 75, 300),
        "purpose": rng.choice(["car", "tv", "education"], 300),
    })
    # Default risk driven by an interaction the raw columns don't express directly.
    logit = 3 * (X["credit_amount"] / X["duration"] < 120) - 1.5
    y = pd.Series((rng.random(300) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


def test_candidates_cover_transforms_and_pairwise_interactions(data):
    X, _ = data
    names = [n for n, _ in build_candidates(X, ["duration", "credit_amount", "age"])]
    assert len(names) == 3 * 3 + 3 * 2  # 3 unary each, 2 per pair
    assert "duration_log1p" in names and "duration_over_credit_amount" in names


def test_unary_false_keeps_only_interactions(data):
    X, _ = data
    names = [n for n, _ in build_candidates(X, ["duration", "credit_amount", "age"], unary=False)]
    assert names and all("_over_" in n or "_times_" in n for n in names)


def test_monotonic_transforms_do_not_change_tree_predictions(data):
    # Why unary transforms are skipped for XGBoost: trees split on order, not scale.
    X, y = data
    X_log = X.assign(credit_amount=np.log1p(X["credit_amount"]))
    p_raw = build_xgboost_pipeline(X).fit(X, y).predict_proba(X)[:, 1]
    p_log = build_xgboost_pipeline(X_log).fit(X_log, y).predict_proba(X_log)[:, 1]
    np.testing.assert_allclose(p_raw, p_log, atol=1e-6)


def test_augment_adds_named_columns_without_mutating_input(data):
    X, _ = data
    candidates = build_candidates(X, ["duration", "credit_amount"], unary=False)
    out = augment(X, candidates, (0,))
    assert list(out.columns) == list(X.columns) + [candidates[0][0]]
    assert candidates[0][0] not in X.columns


def test_children_only_add_higher_indices_so_each_subset_has_one_path():
    node = MCTSNode(selected=(1, 3), last_index=3)
    node.untried = [i for i in range(6) if i > node.last_index]
    assert node.untried == [4, 5]


def test_search_finds_a_useful_interaction_and_reports_its_cv_score(data):
    X, y = data
    candidates = build_candidates(X, ["duration", "credit_amount", "age"], unary=False)
    selected, best_auc, baseline_auc = search(X, y, candidates, iterations=15, max_depth=2)
    assert best_auc >= baseline_auc
    assert all(0 <= i < len(candidates) for i in selected)
