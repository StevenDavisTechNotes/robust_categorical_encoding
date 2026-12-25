"""The package must match the code it was extracted from."""
import copy
import random

import legacy_reference as old
import polars as pl
import torch
from helpers import COLUMNS, make_rows

from robust_categorical_encoding import CategoricalEncoding, augment_by_hiding, sample_combinations


def as_text(rows_df: pl.DataFrame) -> pl.DataFrame:
    return rows_df.with_columns(pl.col("is_fragile").replace_strict({True: "True", False: "False"}, return_dtype=pl.String))


def test_matches_legacy_from_encoding_through_training():
    rows_df = make_rows()
    encoding = CategoricalEncoding.infer(rows_df, columns=COLUMNS, boolean_columns=["is_fragile"])
    known = old.build_categories(as_text(rows_df), COLUMNS)
    placeholders = [old.num_placeholders(c, k) for c, k in zip(COLUMNS, known)]
    widths = [len(k) + p for k, p in zip(known, placeholders)]
    assert widths == [c.width for c in encoding.columns] == [8, 4, 2]

    rows_df = pl.concat([rows_df, pl.DataFrame({"color": ["zinc", "amber"], "size": ["L", "XL"], "is_fragile": [True, False]})])
    encoding = encoding.absorb(rows_df)
    for i, column in enumerate(COLUMNS):
        known[i], placeholders[i] = old.absorb(known[i], placeholders[i], set(as_text(rows_df)[column]))
    assert known[0] == list(encoding.columns[0].values) == ["NULL", "blue", "green", "red", "teal", "white", "amber", "zinc"]

    augmented = augment_by_hiding(num_rows=rows_df.height, columns=COLUMNS, max_hidden_columns=2, rng=random.Random(1))
    target_codes = encoding.encode(rows_df)[augmented.row_index]
    input_codes = encoding.hide(target_codes, augmented.hidden)
    old_targets_df = as_text(rows_df)[augmented.row_index.tolist()]
    old_inputs_df = old_targets_df.with_columns([
        pl.when(pl.Series(augmented.hidden[:, i].numpy())).then(None).otherwise(pl.col(c)).alias(c) for i, c in enumerate(COLUMNS)])
    old_x, old_y = (old.one_hot(df, COLUMNS, known, widths) for df in (old_inputs_df, old_targets_df))
    assert torch.equal(old_x, encoding.to_one_hot(input_codes))
    assert torch.equal(old_y, encoding.to_one_hot(target_codes))

    torch.manual_seed(0)
    old_net = old.LegacyNetwork(encoding.width)
    new_net = copy.deepcopy(old_net)
    old_adam, new_adam = (torch.optim.Adam(n.parameters(), 1e-3) for n in (old_net, new_net))
    for _ in range(20):
        old_loss = old.loss(old_net(old_x), old_y, widths)
        new_loss = encoding.loss(new_net(encoding.to_one_hot(input_codes)), target_codes, mask_placeholders=False)
        assert abs(old_loss.item() - new_loss.item()) < 1e-6
        for adam, loss in ((old_adam, old_loss), (new_adam, new_loss)):
            adam.zero_grad()
            loss.backward()
        for a, b in zip(old_net.parameters(), new_net.parameters()):
            assert a.grad is not None and b.grad is not None
            assert torch.allclose(a.grad, b.grad, atol=1e-6)
        old_adam.step()
        new_adam.step()
    decoded = encoding.decode(new_net(encoding.to_one_hot(input_codes)))
    assert old.decode(old_net(old_x), known, widths) == [as_text(decoded.values)[c].to_list() for c in COLUMNS]


def test_combinations_match_legacy():
    columns = [f"c{i}" for i in range(8)]
    for num_hidden in range(1, 9):
        for num_rows in (1, 5, 28, 29, 500):
            for discount in (1.0, 0.7):
                expected = old.sample_combinations(columns, num_hidden, num_rows, discount, random.Random(3))
                assert expected == sample_combinations(columns, num_hidden, num_rows=num_rows, discount_weight=discount, rng=random.Random(3))
