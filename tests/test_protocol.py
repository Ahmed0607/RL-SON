"""Phase K: layout split and test-seed guard tests."""

import pytest

from son.config import (
    GAIN_BANK_TEST_SEEDS,
    TRAIN_SEEDS_V3,
    VAL_SEEDS,
    assert_no_test_seeds,
)


def test_split_sizes_and_no_overlap():
    assert len(TRAIN_SEEDS_V3) == 21
    assert VAL_SEEDS == (401, 402, 403)
    assert set(TRAIN_SEEDS_V3).isdisjoint(VAL_SEEDS)
    assert set(TRAIN_SEEDS_V3).isdisjoint(GAIN_BANK_TEST_SEEDS)
    assert set(VAL_SEEDS).isdisjoint(GAIN_BANK_TEST_SEEDS)


def test_train_v3_contains_expected_layouts():
    expected = {42, 101, 102, 103, 104, *range(301, 317)}
    assert set(TRAIN_SEEDS_V3) == expected


@pytest.mark.parametrize("seed", GAIN_BANK_TEST_SEEDS)
def test_guard_rejects_each_test_seed(seed):
    with pytest.raises(ValueError, match="Held-out test layout"):
        assert_no_test_seeds([42, seed])


def test_guard_rejects_mixed_list_and_reports_bad_seeds():
    with pytest.raises(ValueError, match=r"\[201, 203\]"):
        assert_no_test_seeds([42, 201, 301, 203])


def test_guard_accepts_train_and_validation_layouts():
    assert_no_test_seeds(TRAIN_SEEDS_V3)
    assert_no_test_seeds(VAL_SEEDS)
    assert_no_test_seeds([])
