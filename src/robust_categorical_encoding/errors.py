from dataclasses import dataclass


class EncodingError(ValueError):
    """Base class for every error this package raises on purpose."""


class SchemaMismatchError(EncodingError):
    def __init__(self, column: str, problem: str, num_rows: int | None = None):
        self.column, self.problem, self.num_rows = column, problem, num_rows
        super().__init__(f"Column {column!r}: {problem}" + (f" ({num_rows} rows)" if num_rows is not None else ""))


class UnknownValuesError(EncodingError):
    def __init__(self, values_by_column: dict[str, list[str]]):
        self.values_by_column = values_by_column
        super().__init__(f"Values not in the encoding; call absorb first: {values_by_column}")


@dataclass(frozen=True)
class Shortage:
    new_values: list[str]
    placeholders_left: int


class PlaceholdersExhaustedError(EncodingError):
    def __init__(self, shortages: dict[str, Shortage]):
        self.shortages = shortages
        super().__init__("Not enough placeholders: " + "; ".join(
            f"{c!r} has {s.placeholders_left} left for {len(s.new_values)} new values {s.new_values}" for c, s in shortages.items()))


class BundleError(EncodingError):
    """The file is not a readable bundle."""
