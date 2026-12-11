"""Calendar-month arithmetic: the unit the networks monitor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True, order=True)
class Month:
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError("month must be in 1..12")

    @classmethod
    def of(cls, moment: datetime) -> Month:
        """The UTC calendar month containing ``moment``."""
        utc = moment.astimezone(UTC)
        return cls(utc.year, utc.month)

    def shift(self, months: int) -> Month:
        year, month0 = divmod(self.year * 12 + self.month - 1 + months, 12)
        return Month(year, month0 + 1)

    @property
    def start(self) -> datetime:
        return datetime(self.year, self.month, 1, tzinfo=UTC)

    @property
    def end(self) -> datetime:
        """Exclusive: the start of the next month."""
        return self.shift(1).start

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"
