"""Loader for the public Kaggle "Predict Chargeback Frauds" dataset.

Source: https://www.kaggle.com/datasets/dmirandaalves/predict-chargeback-frauds-payment

One CSV (``df.csv``), one row per card transaction from a single merchant over May 2015::

    ,Card Number,Date,Amount,CBK
    0,412345******0001,2015-05-01 00:01:54,36.50,No

* ``Card Number`` is already truncated to BIN (first 6) + last 4, the PCI DSS display format.
* ``Date`` is a naive timestamp; the merchant's time zone and currency are not documented.
* ``CBK`` is ``Yes``/``No``: whether the transaction later received a chargeback.

The dataset is **not redistributed** with this repository. Download it from Kaggle and pass
its path to ``cbp benchmark``. On load, the truncated card number is reduced to a salted
hash (a stable per-card key for velocity features) and the issuer BIN; the card number itself
is never kept in memory beyond parsing, and nothing derived from it is written to reports.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

EXPECTED_HEADER = ("", "Card Number", "Date", "Amount", "CBK")
_LABELS = {"Yes": True, "No": False}
_CARD_KEY_SALT = b"cbp-kaggle-benchmark-v1"


class DatasetFormatError(ValueError):
    """The file is not in the expected Kaggle format; the message names the row."""


@dataclass(frozen=True, slots=True)
class CardTransaction:
    """One transaction, with the card reduced to a pseudonymous key and its issuer BIN."""

    row_id: int
    card_key: str
    """Salted SHA-256 of the truncated card number: groups a card's history, nothing more."""
    bin6: str
    """Issuer identification number (first six digits): identifies the bank, not the person."""
    created_at: datetime
    amount: float
    chargeback: bool

    @property
    def network(self) -> str:
        """Card network from the leading digit of the BIN (ISO/IEC 7812 major industry id)."""
        return {"4": "visa", "5": "mastercard", "2": "mastercard", "3": "amex"}.get(
            self.bin6[0], "other"
        )


def card_key(card_number: str) -> str:
    """Stable pseudonymous key for a truncated card number."""
    return hashlib.sha256(_CARD_KEY_SALT + card_number.encode()).hexdigest()[:16]


def _parse_row(line_no: int, row: list[str]) -> CardTransaction:
    if len(row) != len(EXPECTED_HEADER):
        raise DatasetFormatError(f"line {line_no}: expected 5 fields, got {len(row)}")
    raw_id, card, date, amount, label = (field.strip() for field in row)
    if len(card) < 10 or not card[:6].isdigit():
        raise DatasetFormatError(f"line {line_no}: card number is not BIN + masked digits")
    try:
        created_at = datetime.fromisoformat(date)
    except ValueError:
        raise DatasetFormatError(f"line {line_no}: invalid date {date!r}") from None
    try:
        value = float(amount)
    except ValueError:
        raise DatasetFormatError(f"line {line_no}: invalid amount {amount!r}") from None
    if not value >= 0:  # also rejects NaN
        raise DatasetFormatError(f"line {line_no}: amount must be a non-negative number")
    if label not in _LABELS:
        raise DatasetFormatError(f"line {line_no}: CBK must be Yes or No, got {label!r}")
    try:
        row_id = int(raw_id)
    except ValueError:
        raise DatasetFormatError(f"line {line_no}: invalid row id {raw_id!r}") from None
    return CardTransaction(
        row_id=row_id,
        card_key=card_key(card),
        bin6=card[:6],
        created_at=created_at,
        amount=value,
        chargeback=_LABELS[label],
    )


def parse_transactions(lines: Iterable[str]) -> list[CardTransaction]:
    """Parse the CSV and return transactions sorted by time (ties by original row id)."""
    reader = csv.reader(lines)
    header = next(reader, None)
    if header is None or tuple(h.strip() for h in header) != EXPECTED_HEADER:
        raise DatasetFormatError(
            f"unexpected header {header!r}; expected {','.join(EXPECTED_HEADER)!r} "
            "(the df.csv file from the Kaggle archive)"
        )
    rows = [_parse_row(n, row) for n, row in enumerate(reader, start=2) if row]
    if not rows:
        raise DatasetFormatError("the file has a header but no transactions")
    return sorted(rows, key=lambda t: (t.created_at, t.row_id))


def load_transactions(path: Path) -> list[CardTransaction]:
    """Read ``df.csv`` from the Kaggle archive (unzip it first)."""
    with path.open(newline="", encoding="utf-8") as fh:
        return parse_transactions(fh)
