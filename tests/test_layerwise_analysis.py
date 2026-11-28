import numpy as np

from scripts.run_layerwise_analysis import effective_rank, linear_cka, select_stratified_test_rows


def test_effective_rank_bounds_and_zero_case():
    assert effective_rank(np.zeros((4, 3))) == 0.0
    assert 1.0 <= effective_rank(np.eye(3)) <= 3.0


def test_linear_cka_is_one_for_identical_features():
    features = np.arange(30, dtype=np.float64).reshape(10, 3)
    assert np.isclose(linear_cka(features.copy(), features.copy()), 1.0)


def test_linear_cka_does_not_mutate_input_features():
    left = np.arange(30, dtype=np.float64).reshape(10, 3)
    right = np.arange(30, dtype=np.float64).reshape(10, 3) ** 2
    left_before = left.copy()
    right_before = right.copy()

    linear_cka(left, right)

    np.testing.assert_array_equal(left, left_before)
    np.testing.assert_array_equal(right, right_before)


def test_test_sample_selection_is_balanced_and_deterministic():
    rows = [
        {"split": "test", "class": label, "path": f"{label}/{i:03}.png"}
        for label in ("a", "b")
        for i in range(5)
    ]
    selected = select_stratified_test_rows(rows, per_class=2, seed=42)
    assert selected == select_stratified_test_rows(rows, per_class=2, seed=42)
    assert len(selected) == 4
    assert sum(row["class"] == "a" for row in selected) == 2
