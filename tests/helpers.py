import random

import polars as pl

COLUMNS = ["color", "size", "is_fragile"]


def make_rows(num_rows: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = random.Random(seed)
    return pl.DataFrame({
        "color": [rng.choice(["NULL", "blue", "green", "red", "teal", "white"]) for _ in range(num_rows)],
        "size": [rng.choice("LMS") for _ in range(num_rows)],
        "is_fragile": [rng.choice([True, False]) for _ in range(num_rows)],
    })


def example_rows() -> pl.DataFrame:
    return pl.DataFrame({
        "color": ["red", "blue", "NULL", "red"],
        "is_fragile": [True, False, False, True],
        "is_recyclable": [None, True, False, None],
        "weight": [0.5, 4.0, None, 5.0],
    })
