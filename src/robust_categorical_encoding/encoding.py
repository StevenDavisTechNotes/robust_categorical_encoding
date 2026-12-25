"""The slot layout of a whole table. Immutable: every change returns a new encoding."""
import math
from collections.abc import Collection, Iterable, Mapping, Sequence

import polars as pl
import torch
from pydantic import BaseModel, ConfigDict

from . import tensors
from .columns import ColumnEncoding, ColumnKind, check_column
from .errors import PlaceholdersExhaustedError, Shortage, UnknownValuesError
from .tensors import Decoded


class CategoricalEncoding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    columns: tuple[ColumnEncoding, ...]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def width(self) -> int:
        return sum(c.width for c in self.columns)

    @property
    def code_width(self) -> int:
        return sum(c.code_width for c in self.columns)

    @property
    def padding_code(self) -> int:
        return self.width

    @classmethod
    def infer(cls, rows_df: pl.DataFrame, *, columns: Sequence[str], boolean_columns: Collection[str] = (),
              nullable_boolean_columns: Collection[str] = (), ordinal_thresholds: Mapping[str, Iterable[float]] | None = None,
              placeholder_fraction: float = 0.2, placeholders_by_column: Mapping[str, int] | None = None) -> "CategoricalEncoding":
        """Learn the slots from original rows. Columns with no declared kind are categorical."""
        ordinal_thresholds, by_column = ordinal_thresholds or {}, placeholders_by_column or {}
        if placeholder_fraction < 0:
            raise ValueError("placeholder_fraction cannot be negative")
        if rows_df.is_empty():
            raise ValueError("Cannot infer an encoding from an empty table")
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("columns must be non-empty and unique")
        declared = [*boolean_columns, *nullable_boolean_columns, *ordinal_thresholds]
        if len(set(declared)) != len(declared) or not set(declared) | set(by_column) <= set(columns):
            raise ValueError("Each declared column must be in columns and have exactly one kind")
        if set(by_column) & {*boolean_columns, *nullable_boolean_columns} or any(n < 0 for n in by_column.values()):
            raise ValueError("Booleans have no placeholders, and counts cannot be negative")
        out = []
        for name in columns:
            if name in boolean_columns:
                out.append(ColumnEncoding(name=name, kind=ColumnKind.BOOLEAN))
            elif name in nullable_boolean_columns:
                out.append(ColumnEncoding(name=name, kind=ColumnKind.NULLABLE_BOOLEAN))
            elif name in ordinal_thresholds:
                t = sorted(float(v) for v in ordinal_thresholds[name])
                if not t or len(set(t)) != len(t) or not all(map(math.isfinite, t)):
                    raise ValueError(f"{name!r}: thresholds must be non-empty, unique and finite")
                out.append(ColumnEncoding(name=name, kind=ColumnKind.ORDINAL, thresholds=tuple(t), placeholders=by_column.get(name, 2)))
            else:
                check_column(rows_df, name, ColumnKind.CATEGORICAL, None)
                v = sorted(rows_df[name].unique().to_list())
                out.append(ColumnEncoding(name=name, kind=ColumnKind.CATEGORICAL, values=tuple(v),
                                          placeholders=by_column.get(name, math.ceil(placeholder_fraction * len(v)))))
        encoding = cls(columns=tuple(out))
        for c in out:
            check_column(rows_df, c.name, c.kind, None)
        return encoding

    def _visible(self, rows_df: pl.DataFrame, hidden: torch.Tensor | None) -> list[pl.Series | None]:
        if hidden is None:
            return [None] * len(self.columns)
        if hidden.dtype != torch.bool or tuple(hidden.shape) != (rows_df.height, len(self.columns)):
            raise ValueError(f"hidden must be a bool tensor of shape {(rows_df.height, len(self.columns))}")
        return [pl.Series(hidden[:, j].cpu().numpy()) for j in range(len(self.columns))]

    def find_new_values(self, rows_df: pl.DataFrame, *, hidden: torch.Tensor | None = None) -> dict[str, list[str]]:
        """Categorical values that have no slot yet, ignoring hidden cells."""
        found = {}
        for c, h in zip(self.columns, self._visible(rows_df, hidden)):
            check_column(rows_df, c.name, c.kind, h)
            if c.kind == ColumnKind.CATEGORICAL:
                s = rows_df[c.name] if h is None else rows_df[c.name].filter(~h)
                new = sorted(set(s.unique().to_list()) - set(c.values))
                if new:
                    found[c.name] = new
        return found

    def absorb(self, rows_df: pl.DataFrame, *, hidden: torch.Tensor | None = None) -> "CategoricalEncoding":
        """A new encoding in which new values have taken placeholders, in sorted order. All or nothing."""
        new = self.find_new_values(rows_df, hidden=hidden)
        short = {c.name: Shortage(new[c.name], c.placeholders) for c in self.columns if len(new.get(c.name, [])) > c.placeholders}
        if short:
            raise PlaceholdersExhaustedError(short)
        if not new:
            return self
        return CategoricalEncoding(columns=tuple(c if c.name not in new else c.model_copy(update=dict(
            values=c.values + tuple(new[c.name]), placeholders=c.placeholders - len(new[c.name]),
            added=c.added + tuple(new[c.name]), untrained=c.untrained + tuple(new[c.name]))) for c in self.columns))

    def add_threshold(self, column: str, threshold: float) -> "CategoricalEncoding":
        """A new encoding with one more ordinal threshold, anywhere in the order."""
        c, t = next((c for c in self.columns if c.name == column), None), float(threshold)
        if c is None or c.kind != ColumnKind.ORDINAL:
            raise ValueError(f"{column!r} is not an ordinal column")
        if t in c.thresholds or not math.isfinite(t):
            raise ValueError(f"{column!r}: threshold {t} already exists or is not finite")
        if c.placeholders == 0:
            raise PlaceholdersExhaustedError({column: Shortage([str(t)], 0)})
        n = c.model_copy(update=dict(thresholds=c.thresholds + (t,), placeholders=c.placeholders - 1, added=c.added + (t,), untrained=c.untrained + (t,)))
        return CategoricalEncoding(columns=tuple(n if x.name == column else x for x in self.columns))

    def mark_trained(self) -> "CategoricalEncoding":
        """A new encoding with nothing left in untrained."""
        return CategoricalEncoding(columns=tuple(c.model_copy(update=dict(untrained=())) for c in self.columns))

    def unused_slots(self) -> list[int]:
        """Positions of unused placeholders. Zero their input weights when creating a network."""
        out, start = [], 0
        for c in self.columns:
            out += range(start + c.num_used, start + c.width)
            start += c.width
        return out

    def readiness(self, rows_df: pl.DataFrame) -> pl.DataFrame:
        """One row per categorical value: rows seen in rows_df, added since infer, trained."""
        rows = []
        for c in self.columns:
            if c.kind == ColumnKind.CATEGORICAL:
                counts = dict(rows_df[c.name].value_counts().iter_rows())
                rows += [dict(column=c.name, value=v, rows=counts.get(v, 0), added=v in c.added, trained=v not in c.untrained) for v in c.values]
        return pl.DataFrame(rows, schema=dict(column=pl.String, value=pl.String, rows=pl.Int64, added=pl.Boolean, trained=pl.Boolean))

    def row_weights(self, rows_df: pl.DataFrame, *, max_weight: float = 20.0) -> torch.Tensor:
        """Sampling weights that boost rows holding rare values added since infer."""
        w = pl.repeat(1.0, rows_df.height, eager=True)
        for c in self.columns:
            if c.kind != ColumnKind.CATEGORICAL or not c.added:
                continue
            counts = dict(rows_df[c.name].value_counts().iter_rows())
            original = sorted(counts[v] for v in c.values if v not in c.added and counts.get(v))
            if not original:
                continue
            median = original[(len(original) - 1) // 2]
            boost = {v: min(max(median / counts[v], 1.0), max_weight) for v in c.added if counts.get(v)}
            col = rows_df[c.name].replace_strict(boost, default=1.0, return_dtype=pl.Float64)
            w = pl.select(pl.max_horizontal(w, col)).to_series()
        return torch.tensor(w.to_numpy(), dtype=torch.float64)

    def encode(self, rows_df: pl.DataFrame, *, hidden: torch.Tensor | None = None) -> torch.Tensor:
        """Slot numbers, int32, shape (rows, code_width), in row order. Hidden cells become padding_code."""
        new = self.find_new_values(rows_df, hidden=hidden)
        if new:
            raise UnknownValuesError(new)
        codes = tensors.encode(self.columns, rows_df)
        return codes if hidden is None else self.hide(codes, hidden)

    def hide(self, codes: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """A copy of codes with the hidden cells replaced by padding_code. hidden has shape (rows, columns)."""
        return tensors.hide(self.columns, codes, hidden)

    def to_one_hot(self, codes: torch.Tensor) -> torch.Tensor:
        """float32, shape (rows, width). Hidden cells are all zeros. Call it per batch."""
        return tensors.to_one_hot(self.columns, codes)

    def loss(self, scores: torch.Tensor, target_codes: torch.Tensor, *, mask_placeholders: bool = True) -> torch.Tensor:
        """Mean of the column losses; padding targets are skipped. mask_placeholders=False reproduces the legacy loss."""
        return tensors.loss(self.columns, scores, target_codes, mask_placeholders)

    def decode(self, scores: torch.Tensor) -> Decoded:
        """The best value and its probability per column. Never an unused placeholder."""
        return tensors.decode(self.columns, scores)
