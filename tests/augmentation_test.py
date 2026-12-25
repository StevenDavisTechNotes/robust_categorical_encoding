import random

import pytest
import torch

from robust_categorical_encoding import augment_by_hiding, sample_combinations

COLUMNS = ["a", "b", "c", "d"]


def test_layout():
    result = augment_by_hiding(num_rows=50, columns=COLUMNS, max_hidden_columns=3, rng=random.Random(0),
                               hideable_columns=["a", "b", "d"], eligible_rows=range(10, 20))
    assert result.row_index[:50].tolist() == list(range(50)) and not result.hidden[:50].any()
    extra_rows, extra_hidden = result.row_index[50:], result.hidden[50:]
    assert set(extra_rows.tolist()) <= set(range(10, 20))
    assert not extra_hidden[:, 2].any()
    # 10 eligible rows: 3 combinations x 3 rows, 3 x 3, then 1 x 10
    assert torch.bincount(extra_hidden.sum(1)).tolist() == [0, 9, 9, 10]


def test_same_seed_same_rows():
    first, second = (augment_by_hiding(num_rows=30, columns=COLUMNS, max_hidden_columns=4, rng=random.Random(5)) for _ in range(2))
    assert torch.equal(first.row_index, second.row_index) and torch.equal(first.hidden, second.hidden)


@pytest.mark.parametrize(("num_rows", "eligible_rows"), [(5, []), (0, None)])
def test_nothing_eligible(num_rows, eligible_rows):
    result = augment_by_hiding(num_rows=num_rows, columns=COLUMNS, max_hidden_columns=2, rng=random.Random(0), eligible_rows=eligible_rows)
    assert result.hidden.shape == (num_rows, 4) and not result.hidden.any()


def test_too_many_hidden_columns():
    with pytest.raises(ValueError, match="max_hidden_columns=5"):
        augment_by_hiding(num_rows=5, columns=COLUMNS, max_hidden_columns=5, rng=random.Random(0))
    with pytest.raises(ValueError, match="Cannot hide 5"):
        sample_combinations(COLUMNS, 5, num_rows=5, discount_weight=1.0, rng=random.Random(0))
