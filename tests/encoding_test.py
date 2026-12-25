import polars as pl
import pytest
import torch
from helpers import COLUMNS, example_rows, make_rows

from robust_categorical_encoding import CategoricalEncoding, PlaceholdersExhaustedError, SchemaMismatchError, UnknownValuesError


@pytest.fixture
def encoding() -> CategoricalEncoding:
    return CategoricalEncoding.infer(make_rows(), columns=COLUMNS, boolean_columns=["is_fragile"])


def add_rows(**values) -> pl.DataFrame:
    return pl.concat([make_rows(), pl.DataFrame(values)])


def test_absorb_keeps_positions_and_width(encoding):
    bigger = encoding.absorb(add_rows(color=["zinc", "amber"], size=["S", "S"], is_fragile=[True, True]))
    assert bigger.columns[0].values == (*encoding.columns[0].values, "amber", "zinc")
    assert (bigger.width, bigger.code_width) == (encoding.width, encoding.code_width)
    assert bigger.columns[0].placeholders == 0
    assert bigger.columns[0].untrained == bigger.columns[0].added == ("amber", "zinc")
    assert bigger.mark_trained().columns[0].untrained == ()
    assert bigger.mark_trained().columns[0].added == ("amber", "zinc")
    assert torch.equal(encoding.encode(make_rows()), bigger.encode(make_rows()))


def test_nothing_new_returns_same_encoding(encoding):
    assert encoding.absorb(make_rows()) is encoding


def test_exhausted_lists_every_column_and_app_can_hide_the_extras(encoding):
    rows_df = add_rows(color=["a", "b", "c"], size=["x", "y", "S"], is_fragile=[True] * 3)
    with pytest.raises(PlaceholdersExhaustedError) as error:
        encoding.absorb(rows_df)
    assert {c: (s.new_values, s.placeholders_left) for c, s in error.value.shortages.items()} == {
        "color": (["a", "b", "c"], 2), "size": (["x", "y"], 1)}
    with pytest.raises(UnknownValuesError):
        encoding.encode(rows_df)

    new = encoding.find_new_values(rows_df)
    hidden = torch.tensor([[row[c] in new.get(c, []) for c in COLUMNS] for row in rows_df.iter_rows(named=True)])
    assert encoding.absorb(rows_df, hidden=hidden) is encoding
    assert encoding.encode(rows_df, hidden=hidden)[-3:, 0].tolist() == [encoding.padding_code] * 3


def test_extra_and_reordered_columns_do_not_matter(encoding):
    rows_df = make_rows()
    shuffled_df = rows_df.select("is_fragile", pl.lit(1).alias("other"), "size", "color")
    assert torch.equal(encoding.encode(rows_df), encoding.encode(shuffled_df))


@pytest.mark.parametrize("change", [
    pl.lit(None, dtype=pl.Boolean).alias("is_fragile"),
    pl.lit(None, dtype=pl.String).alias("color"),
    pl.lit("True").alias("is_fragile"),
    pl.lit(1).alias("size"),
])
def test_wrong_data_is_rejected(encoding, change):
    with pytest.raises(SchemaMismatchError):
        encoding.encode(make_rows().with_columns(change))


def test_missing_column_is_rejected(encoding):
    with pytest.raises(SchemaMismatchError, match="size"):
        encoding.encode(make_rows().drop("size"))


def test_null_is_accepted_where_hidden(encoding):
    rows_df = make_rows(1).with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_fragile"))
    assert encoding.encode(rows_df, hidden=torch.tensor([[False, False, True]]))[0, 2] == encoding.padding_code


@pytest.mark.parametrize("options", [
    {"boolean_columns": ["is_fragile"], "nullable_boolean_columns": ["is_fragile"]},
    {"boolean_columns": ["missing"]},
    {"ordinal_thresholds": {"weight": [1, 1]}},
    {"ordinal_thresholds": {"weight": []}},
    {"ordinal_thresholds": {"weight": [float("inf")]}},
    {"placeholder_fraction": -0.1},
    {"boolean_columns": ["is_fragile"], "placeholders_by_column": {"is_fragile": 1}},
])
def test_bad_declarations_are_rejected(options):
    with pytest.raises(ValueError):
        CategoricalEncoding.infer(example_rows(), columns=["color", "is_fragile", "weight"], **options)


def test_boolean_slots_do_not_depend_on_data():
    for values in ([True], [False], [True, False]):
        rows_df = pl.DataFrame({"a": values, "b": values})
        encoding = CategoricalEncoding.infer(rows_df, columns=["a", "b"], boolean_columns=["a"], nullable_boolean_columns=["b"])
        assert [c.width for c in encoding.columns] == [2, 3]


def test_row_weights_boost_only_rare_added_values(encoding):
    one = add_rows(color=["zinc"], size=["S"], is_fragile=[True])
    grown = encoding.absorb(one)
    weights = grown.row_weights(one)
    assert weights[-1] == 20 and (weights[:-1] == 1).all()
    assert grown.row_weights(one, max_weight=5)[-1] == 5
    many = add_rows(color=["zinc"] * 300, size=["S"] * 300, is_fragile=[True] * 300)
    assert (encoding.absorb(many).row_weights(many) == 1).all()
    assert (encoding.row_weights(make_rows()) == 1).all()


def test_readiness(encoding):
    one = add_rows(color=["zinc"], size=["S"], is_fragile=[True])
    report = encoding.absorb(one).readiness(one)
    assert report.filter(pl.col("value") == "zinc").rows() == [("color", "zinc", 1, True, False)]
    assert report.filter(pl.col("added")).height == 1
