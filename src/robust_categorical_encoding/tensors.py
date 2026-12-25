"""Tensor math for a slot layout. Everything here depends on slot positions."""
from dataclasses import dataclass

import polars as pl
import torch
import torch.nn.functional as F

from .columns import ColumnEncoding, ColumnKind

Columns = tuple[ColumnEncoding, ...]


@dataclass(frozen=True)
class Decoded:
    values: pl.DataFrame
    scores: pl.DataFrame


def total_width(columns: Columns) -> int:
    return sum(c.width for c in columns)


def _to_int64(series: pl.Series) -> torch.Tensor:
    return torch.tensor(series.to_numpy(), dtype=torch.int64)


def encode(columns: Columns, rows_df: pl.DataFrame) -> torch.Tensor:
    """Cells that are null or unknown get an arbitrary slot; the caller has checked that they are hidden."""
    padding, parts, start = total_width(columns), [], 0
    for c in columns:
        series = rows_df[c.name]
        if c.kind == ColumnKind.CATEGORICAL:
            slot = series.replace_strict({v: i for i, v in enumerate(c.values)}, default=0, return_dtype=pl.Int32)
            parts.append(start + _to_int64(slot))
        elif c.kind == ColumnKind.BOOLEAN:
            parts.append(start + _to_int64(series.cast(pl.Int32).fill_null(0)))
        elif c.kind == ColumnKind.NULLABLE_BOOLEAN:
            parts.append(start + _to_int64((series.cast(pl.Int32) + 1).fill_null(0)))
        else:
            parts.append(start + _to_int64(series.is_not_null().cast(pl.Int32)))
            for i, threshold in enumerate(c.thresholds):
                reached = _to_int64((series.cast(pl.Float64) >= threshold).fill_null(False).cast(pl.Int32)).bool()
                parts.append(torch.where(reached, start + 2 + i, padding))
            parts += [torch.full((rows_df.height,), padding)] * c.placeholders
        start += c.width
    return torch.stack(parts, dim=1).to(torch.int32)


def hide(columns: Columns, codes: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    repeats = torch.tensor([c.code_width for c in columns], device=hidden.device)
    return codes.masked_fill(hidden.repeat_interleave(repeats, dim=1), total_width(columns))


def to_one_hot(columns: Columns, codes: torch.Tensor) -> torch.Tensor:
    width = total_width(columns)
    # The extra last slot collects the padding code and is then dropped.
    return torch.zeros(len(codes), width + 1, device=codes.device).scatter_(1, codes.long(), 1.0)[:, :width]


def loss(columns: Columns, scores: torch.Tensor, target_codes: torch.Tensor, mask_placeholders: bool) -> torch.Tensor:
    padding, terms, start, position = total_width(columns), [], 0, 0
    for c in columns:
        code = target_codes[:, position].long()
        valid = code != padding
        if valid.any():
            if c.kind == ColumnKind.ORDINAL:
                num_thresholds = len(c.thresholds)
                known = code[valid] == start + 1
                logits = scores[valid, start:start + 2 + num_thresholds]
                reached = target_codes[valid, position + 1:position + 1 + num_thresholds] != padding
                null_loss = F.binary_cross_entropy_with_logits(logits[:, 0], (~known).to(logits.dtype), reduction="none")
                threshold_loss = F.binary_cross_entropy_with_logits(logits[:, 2:], reached.to(logits.dtype), reduction="none")[known]
                terms.append(torch.cat([null_loss, threshold_loss.flatten()]).mean())
            else:
                stop = start + (c.num_used if mask_placeholders else c.width)
                terms.append(F.cross_entropy(scores[valid, start:stop], code[valid] - start))
        start += c.width
        position += c.code_width
    return torch.stack(terms).mean() if terms else scores.sum() * 0.0


def _number(value: float) -> str:
    """The shortest text that reads back as exactly this number, so that different thresholds never look alike."""
    return repr(value).removesuffix(".0")


def _band_label(low: float | None, high: float | None) -> str:
    upper = "" if high is None else _number(high)
    if low is None:
        return f"<{upper}"
    return f">={_number(low)}" if high is None else f"{_number(low)} to <{upper}"


def _decode_ordinal(c: ColumnEncoding, logits: torch.Tensor) -> tuple[pl.Series, pl.Series]:
    order = sorted(range(len(c.thresholds)), key=lambda i: c.thresholds[i])
    edges = [None, *(c.thresholds[i] for i in order), None]
    p_null = torch.sigmoid(logits[:, 0])
    p_reached = torch.sigmoid(logits[:, 2:][:, order])
    # Count thresholds from low to high, stopping at the first "no".
    band = (p_reached > 0.5).int().cumprod(dim=1).sum(dim=1, keepdim=True)
    ones = torch.ones(len(logits), 1)
    p_edges = torch.cat([ones, p_reached, ones * 0], dim=1)
    p_band = (p_edges.gather(1, band) - p_edges.gather(1, band + 1)).clamp(min=0).squeeze(1) * (1 - p_null)
    is_null = p_null > 0.5
    labels = [None if n else _band_label(edges[b], edges[b + 1]) for n, b in zip(is_null.tolist(), band.squeeze(1).tolist())]
    return pl.Series(labels, dtype=pl.String), pl.Series(torch.where(is_null, p_null, p_band).tolist(), dtype=pl.Float64)


@torch.no_grad()
def decode(columns: Columns, scores: torch.Tensor) -> Decoded:
    values, probabilities, start = {}, {}, 0
    scores = scores.cpu()
    for c in columns:
        logits = scores[:, start:start + c.num_used]
        if c.kind == ColumnKind.ORDINAL:
            values[c.name], probabilities[c.name] = _decode_ordinal(c, logits)
        else:
            p, best = torch.softmax(logits, dim=1).max(dim=1)
            slots: tuple = {ColumnKind.CATEGORICAL: c.values, ColumnKind.BOOLEAN: (False, True)}.get(c.kind, (None, False, True))
            dtype = pl.String if c.kind == ColumnKind.CATEGORICAL else pl.Boolean
            values[c.name] = pl.Series([slots[i] for i in best.tolist()], dtype=dtype)
            probabilities[c.name] = pl.Series(p.tolist(), dtype=pl.Float64)
        start += c.width
    return Decoded(pl.DataFrame(values), pl.DataFrame(probabilities))
