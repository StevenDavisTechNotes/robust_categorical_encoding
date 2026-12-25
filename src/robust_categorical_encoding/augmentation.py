import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AugmentedRows:
    """row_index[i] is the original row behind row i; hidden has shape (rows, columns)."""
    row_index: torch.Tensor
    hidden: torch.Tensor


def sample_combinations(columns: Sequence[str], num_hidden: int, *, num_rows: int, discount_weight: float,
                        rng: random.Random) -> tuple[list[tuple[str, ...]], int]:
    """Which column combinations to hide, and how many rows to sample for each."""
    if not 1 <= num_hidden <= len(columns):
        raise ValueError(f"Cannot hide {num_hidden} columns at once since {len(columns)} are available: {list(columns)}")
    most = math.ceil(discount_weight ** num_hidden * num_rows)
    total = math.comb(len(columns), num_hidden)
    combos = itertools.combinations(columns, num_hidden)
    if total < most:
        return list(combos), most // total
    chosen = set(rng.sample(range(total), most))
    return [c for i, c in enumerate(combos) if i in chosen], 1


def augment_by_hiding(*, num_rows: int, columns: Sequence[str], max_hidden_columns: int, rng: random.Random, discount_weight: float = 1.0,
                      hideable_columns: Sequence[str] | None = None, eligible_rows: Sequence[int] | None = None) -> AugmentedRows:
    """All rows with nothing hidden, then copies of eligible rows with 1 to max_hidden_columns hidden."""
    if not 0 < discount_weight <= 1:
        raise ValueError("discount_weight must be above 0 and at most 1")
    hideable = list(columns if hideable_columns is None else hideable_columns)
    eligible = list(range(num_rows) if eligible_rows is None else eligible_rows)
    position = {c: i for i, c in enumerate(columns)}
    if max_hidden_columns > len(hideable) or max_hidden_columns < 0:
        raise ValueError(f"max_hidden_columns={max_hidden_columns} but {len(hideable)} columns may be hidden")
    index, cells = list(range(num_rows)), []
    if eligible:
        for k in range(1, max_hidden_columns + 1):
            combos, size = sample_combinations(hideable, k, num_rows=len(eligible), discount_weight=discount_weight, rng=rng)
            for combo in combos:
                for row in rng.sample(eligible, size):
                    cells += [(len(index), position[c]) for c in combo]
                    index.append(row)
    hidden = torch.zeros(len(index), len(columns), dtype=torch.bool)
    if cells:
        r, c = torch.tensor(cells).T
        hidden[r, c] = True
    return AugmentedRows(torch.tensor(index, dtype=torch.int64), hidden)
