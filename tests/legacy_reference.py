"""Frozen copy of the behavior this package was extracted from. Do not improve it."""
import itertools
import math
import random

import polars as pl
import torch
import torch.nn.functional as F
from torch import nn


def build_categories(rows_df: pl.DataFrame, columns: list[str], null_value: str = "NULL") -> list[list[str]]:
    """Known values per column: the null value first if present, then the rest sorted."""
    result = []
    for column in columns:
        values = set(rows_df[column].drop_nulls().unique().to_list())
        rest = sorted(values - {null_value})
        result.append([null_value] + rest if null_value in values else rest)
    return result


def num_placeholders(column: str, known: list[str]) -> int:
    return 0 if column.startswith("is_") else math.ceil(0.2 * len(known))


def absorb(known: list[str], placeholders: int, present: set[str]) -> tuple[list[str], int]:
    """New values are appended in sorted order, each using up one placeholder."""
    new = sorted(present - set(known))
    if len(new) > placeholders:
        raise ValueError(f"{len(new)} new values but only {placeholders} placeholders: {new}")
    return known + new, placeholders - len(new)


def one_hot(rows_df: pl.DataFrame, columns: list[str], known: list[list[str]], widths: list[int]) -> torch.Tensor:
    """None and unknown values become all zeros."""
    blocks = []
    for column, values, width in zip(columns, known, widths):
        block = torch.zeros(rows_df.height, width)
        for row, value in enumerate(rows_df[column].to_list()):
            if value in values:
                block[row, values.index(value)] = 1.0
        blocks.append(block)
    return torch.cat(blocks, dim=1)


def loss(logits: torch.Tensor, target: torch.Tensor, widths: list[int]) -> torch.Tensor:
    """Mean over columns of cross-entropy. Placeholders take part in the softmax."""
    total, num_columns, start = torch.tensor(0.0), 0, 0
    for width in widths:
        column_logits, column_target = logits[:, start:start + width], target[:, start:start + width]
        start += width
        valid = column_target.sum(dim=1) > 0
        if not valid.any():
            continue
        total = total + F.cross_entropy(column_logits[valid], column_target[valid].argmax(dim=1))
        num_columns += 1
    if num_columns == 0:
        return torch.tensor(0.0, requires_grad=True)
    return total / num_columns


def decode(logits: torch.Tensor, known: list[list[str]], widths: list[int]) -> list[list[str]]:
    """Highest-scoring known value per column. Unused placeholders are never chosen."""
    result, start = [], 0
    for values, width in zip(known, widths):
        best = logits[:, start:start + len(values)].argmax(dim=1).tolist()
        result.append([values[i] for i in best])
        start += width
    return result


def sample_combinations(columns: list[str], num_hidden: int, num_rows: int, discount: float, rng: random.Random):
    """Returns (combinations, rows to sample for each combination)."""
    max_samples = math.ceil(discount ** num_hidden * num_rows)
    num_combinations = math.comb(len(columns), num_hidden)
    if num_combinations < max_samples:
        return list(itertools.combinations(columns, num_hidden)), max(1, max_samples // num_combinations)
    chosen = set(rng.sample(range(num_combinations), max_samples))
    return [c for i, c in enumerate(itertools.combinations(columns, num_hidden)) if i in chosen], 1


class LegacyNetwork(nn.Module):
    def __init__(self, width: int, embedding_size: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, max(embedding_size, width * 3 // 4)), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(max(embedding_size, width * 3 // 4), embedding_size))
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, width * 3 // 4), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(width * 3 // 4, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
