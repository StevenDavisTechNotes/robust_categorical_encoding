"""One column: its kind, its slots and the data it accepts."""
from enum import StrEnum

import polars as pl
from pydantic import BaseModel, ConfigDict

from .errors import SchemaMismatchError


class ColumnKind(StrEnum):
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    NULLABLE_BOOLEAN = "nullable_boolean"
    ORDINAL = "ordinal"


class ColumnEncoding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    kind: ColumnKind
    values: tuple[str, ...] = ()
    thresholds: tuple[float, ...] = ()
    placeholders: int = 0
    # Values or thresholds that arrived after infer, and those not yet trained on.
    added: tuple[str | float, ...] = ()
    untrained: tuple[str | float, ...] = ()

    @property
    def num_used(self) -> int:
        """Slots in use. Unused placeholders come after them."""
        return {ColumnKind.CATEGORICAL: len(self.values), ColumnKind.BOOLEAN: 2, ColumnKind.NULLABLE_BOOLEAN: 3,
                ColumnKind.ORDINAL: 2 + len(self.thresholds)}[self.kind]

    @property
    def width(self) -> int:
        return self.num_used + self.placeholders

    @property
    def code_width(self) -> int:
        """Positions in the code table. An ordinal needs one for null or known, plus one per threshold it can hold."""
        return self.width - 1 if self.kind == ColumnKind.ORDINAL else 1


def check_column(rows_df: pl.DataFrame, name: str, kind: ColumnKind, hidden: pl.Series | None) -> None:
    """Raise SchemaMismatchError if the data does not fit the kind. Hidden cells are not checked."""
    if name not in rows_df.columns:
        raise SchemaMismatchError(name, "missing from the table")
    s = rows_df[name]
    ok = {ColumnKind.CATEGORICAL: s.dtype == pl.String, ColumnKind.BOOLEAN: s.dtype == pl.Boolean,
          ColumnKind.NULLABLE_BOOLEAN: s.dtype == pl.Boolean, ColumnKind.ORDINAL: s.dtype.is_numeric()}[kind]
    if not ok:
        raise SchemaMismatchError(name, f"dtype {s.dtype} does not fit kind {kind.value}")
    if hidden is not None:
        s = s.filter(~hidden)
    if kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN) and s.null_count():
        raise SchemaMismatchError(name, f"null is not allowed for kind {kind.value}", s.null_count())
    if kind == ColumnKind.ORDINAL and s.dtype.is_float() and (n := int(s.is_nan().sum() or 0)):
        raise SchemaMismatchError(name, "NaN is not allowed", n)
