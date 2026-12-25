import polars as pl
import pytest
import torch
from helpers import example_rows
from torch import nn

from robust_categorical_encoding import CategoricalEncoding, PlaceholdersExhaustedError, SchemaMismatchError


@pytest.fixture
def encoding() -> CategoricalEncoding:
    rows_df = example_rows()
    return CategoricalEncoding.infer(
        rows_df, columns=rows_df.columns, boolean_columns=["is_fragile"], nullable_boolean_columns=["is_recyclable"],
        ordinal_thresholds={"weight": [1, 3, 5]})


def test_worked_example(encoding):
    assert (encoding.width, encoding.code_width, encoding.padding_code) == (16, 9, 16)
    assert encoding.unused_slots() == [3, 14, 15]
    assert encoding.encode(example_rows()).tolist() == [
        [2, 5, 6, 10, 16, 16, 16, 16, 16],
        [1, 4, 8, 10, 11, 12, 16, 16, 16],
        [0, 4, 7, 9, 16, 16, 16, 16, 16],
        [2, 5, 6, 10, 11, 12, 13, 16, 16]]


def test_hidden_differs_from_null_and_from_lowest_band(encoding):
    hidden = torch.zeros(4, 4, dtype=torch.bool)
    hidden[1, 3] = True
    weight = encoding.to_one_hot(encoding.encode(example_rows(), hidden=hidden))[:, 9:]
    assert weight.tolist() == [[0, 1, 0, 0, 0, 0, 0], [0] * 7, [1, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0, 0]]


@pytest.mark.parametrize("threshold", [4, 11, 0.1])
def test_adding_a_threshold_leaves_other_slots_alone(encoding, threshold):
    grown = encoding.add_threshold("weight", threshold)
    before, after = (e.to_one_hot(e.encode(example_rows())) for e in (encoding, grown))
    assert before.shape == after.shape
    assert torch.equal(before[:, :14], after[:, :14])
    assert after[:, 14].tolist() == [float(w is not None and w >= threshold) for w in example_rows()["weight"]]
    assert (after[:, 15] == 0).all()


def test_threshold_errors(encoding):
    with pytest.raises(ValueError):
        encoding.add_threshold("weight", 3)
    with pytest.raises(ValueError):
        encoding.add_threshold("color", 3)
    with pytest.raises(PlaceholdersExhaustedError):
        encoding.add_threshold("weight", 7).add_threshold("weight", 9).add_threshold("weight", 11)


def test_nan_is_rejected(encoding):
    with pytest.raises(SchemaMismatchError, match="NaN"):
        encoding.encode(example_rows().with_columns(pl.lit(float("nan")).alias("weight")))


def test_decode_returns_the_original(encoding):
    encoding = encoding.add_threshold("weight", 4)
    codes = encoding.encode(example_rows())
    scores = encoding.to_one_hot(codes) * 20 - 10
    decoded = encoding.decode(scores)
    assert decoded.values.drop("weight").equals(example_rows().drop("weight"))
    assert decoded.values["weight"].to_list() == ["<1", "4 to <5", None, ">=5"]
    assert decoded.scores.min_horizontal().min() > 0.99
    assert encoding.loss(scores, codes) < 1e-3


def test_decode_never_contradicts_itself_or_picks_a_placeholder(encoding):
    scores = torch.full((1, encoding.width), -10.0)
    scores[0, encoding.unused_slots()] = 50.0
    scores[0, 13] = 10.0  # >=5 is on while >=1 and >=3 are off
    decoded = encoding.decode(scores)
    assert decoded.values["weight"].to_list() == ["<1"]
    assert decoded.values["color"][0] in encoding.columns[0].values


def test_padding_targets_are_skipped(encoding):
    codes = encoding.encode(example_rows())
    scores = torch.randn(4, encoding.width, requires_grad=True)
    encoding.loss(scores, torch.full_like(codes, encoding.padding_code)).backward()
    assert scores.grad is not None and (scores.grad == 0).all()

    hidden = torch.zeros(4, 4, dtype=torch.bool)
    hidden[:, 0] = True
    scores = torch.randn(4, encoding.width, requires_grad=True)
    encoding.loss(scores, encoding.hide(codes, hidden)).backward()
    assert scores.grad is not None and (scores.grad[:, :4] == 0).all() and (scores.grad[:, 4:6] != 0).all()


def test_unused_placeholders_get_no_gradient(encoding):
    scores = torch.randn(4, encoding.width, requires_grad=True)
    encoding.loss(scores, encoding.encode(example_rows())).backward()
    assert scores.grad is not None and (scores.grad[:, encoding.unused_slots()] == 0).all()


def test_embedding_bag_equals_linear(encoding):
    bag = nn.EmbeddingBag(encoding.width + 1, 7, mode="sum", padding_idx=encoding.padding_code)
    linear = nn.Linear(encoding.width, 7, bias=False)
    with torch.no_grad():
        linear.weight.copy_(bag.weight[:-1].T)
    codes = encoding.encode(example_rows())
    assert torch.allclose(bag(codes), linear(encoding.to_one_hot(codes)), atol=1e-6)


def test_close_thresholds_get_distinct_labels() -> None:
    rows_df = pl.DataFrame({"weight": [999_999.0, 1_000_000.0, 1_000_001.0]})
    encoding = CategoricalEncoding.infer(rows_df, columns=["weight"], ordinal_thresholds={"weight": [1_000_000, 1_000_001]})
    decoded = encoding.decode(encoding.to_one_hot(encoding.encode(rows_df)) * 20 - 10)
    assert decoded.values["weight"].to_list() == ["<1000000", "1000000 to <1000001", ">=1000001"]
