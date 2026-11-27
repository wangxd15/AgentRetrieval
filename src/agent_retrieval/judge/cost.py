"""Jev pricing: ``judge/prices.json`` and ``Usage.cost_usd`` (judge SPEC section 2.8, JD13).

Jev bills input tokens only, at one published rate; ``judge/prices.json`` carries that rate per
accepted model id and its provenance. A batch is priced by the model the server reported, falling
back to the model that was requested; when neither has an entry the whole call's ``cost_usd`` is
``None`` - an unknown price is reported as unknown, never estimated (TESTING_POLICY section 4).
A call with no live batch (every batch cached, or no candidates) costs ``0.0``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

PRICES_NAME: Final = "prices.json"


class ModelPrice(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    input_usd_per_1m: float | None = None
    output_usd_per_1m: float | None = 0.0


class PriceSource(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    url: str
    title: str
    retrieved_utc: str


class PriceTable(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    currency: str
    unit: str
    source: PriceSource
    models: dict[str, ModelPrice]


def load_prices() -> PriceTable | None:
    """``judge/prices.json``, or ``None`` when it is missing or unreadable.

    A missing table only makes ``cost_usd`` unknown; it must never fail a judgment.
    """
    path = Path(__file__).with_name(PRICES_NAME)
    try:
        return PriceTable.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def unit_price(table: PriceTable | None, *models: str | None) -> float | None:
    """The input rate of the first model with an entry, in the order given."""
    if table is None:
        return None
    for model in models:
        if model is None:
            continue
        entry = table.models.get(model)
        if entry is not None:
            return entry.input_usd_per_1m
    return None


def batch_cost(rate: float | None, input_tokens: int) -> float | None:
    """One batch's cost from its input tokens; ``None`` when the rate is unknown."""
    if rate is None:
        return None
    return input_tokens * rate / 1_000_000


def price_source(table: PriceTable | None, model: str) -> dict[str, object] | None:
    """The rate and its provenance for ``RunManifest.config``; ``None`` without an entry."""
    if table is None:
        return None
    entry = table.models.get(model)
    if entry is None:
        return None
    return {
        "model": model,
        "currency": table.currency,
        "unit": table.unit,
        "input_usd_per_1m": entry.input_usd_per_1m,
        "output_usd_per_1m": entry.output_usd_per_1m,
        "url": table.source.url,
        "title": table.source.title,
        "retrieved_utc": table.source.retrieved_utc,
    }


__all__ = [
    "PRICES_NAME",
    "ModelPrice",
    "PriceSource",
    "PriceTable",
    "batch_cost",
    "load_prices",
    "price_source",
    "unit_price",
]
