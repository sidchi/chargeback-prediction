"""Card-network dispute monitoring programmes, as the merchant-level rules a forecast is judged by.

The two networks count differently, and the differences decide how a ratio is forecast:

* Both count disputes in the month they **arrive**, not the month of the charge. A bad week of
  sales in March shows up in April, May and June.
* **Visa VAMP** (Visa Acquirer Monitoring Program, which replaced VDMP and VFMP in 2025) adds
  fraud reports (TC40) to disputes (TC15) and divides by the settled transactions of the *same*
  month. A fraud dispute therefore usually counts twice.
* **Mastercard ECP** (Excessive Chargeback Program, tiers ECM and HECM) divides this month's
  first chargebacks by the *previous* month's transactions, so a slow sales month raises the
  next month's ratio on an unchanged dispute count.

A merchant is identified only when the ratio **and** a minimum monthly count are both reached.

Thresholds below were checked against public summaries in December 2026 (Visa's VAMP fact
sheet; Mastercard ECP as published by acquirers). They differ by region and change over time:
treat them as defaults to confirm with your acquirer, not as authoritative rules. Pre-dispute
resolutions and Compelling Evidence 3.0, which remove items from the VAMP count, are not
modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from chargeback_prediction.reason_codes import Network


@dataclass(frozen=True, slots=True)
class Programme:
    key: str
    name: str
    network: Network
    ratio_threshold: float
    """Identification threshold as a fraction: 0.015 is 150 basis points."""
    min_count: int
    """Monthly count that must also be reached."""
    denominator_lag_months: int
    """0: transactions of the month itself; 1: transactions of the previous month."""
    counts_fraud_reports: bool
    """Whether fraud reports (TC40) are added to the dispute count."""

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio_threshold < 1.0:
            raise ValueError("ratio_threshold must be in (0, 1)")
        if self.min_count < 0:
            raise ValueError("min_count must be >= 0")
        if self.denominator_lag_months not in (0, 1):
            raise ValueError("denominator_lag_months must be 0 or 1")

    def identifies(self, count: int, transactions: int) -> bool:
        """Whether a month with ``count`` items over ``transactions`` meets both conditions."""
        if transactions <= 0:
            return False
        return count >= self.min_count and count / transactions >= self.ratio_threshold

    def trigger_count(self, transactions: float) -> int:
        """Smallest monthly count that identifies a merchant with this denominator."""
        # The epsilon keeps 0.015 * 10_000 = 150.00000000000003 from rounding up to 151.
        return max(self.min_count, math.ceil(self.ratio_threshold * transactions - 1e-9))


VAMP = Programme(
    key="visa_vamp",
    name="Visa VAMP Excessive Merchant",
    network=Network.VISA,
    ratio_threshold=0.015,
    min_count=1_500,
    denominator_lag_months=0,
    counts_fraud_reports=True,
)
"""AP, Canada, EU and US from 1 April 2026 (220 bps before that)."""

ECM = Programme(
    key="mastercard_ecm",
    name="Mastercard ECM",
    network=Network.MASTERCARD,
    ratio_threshold=0.015,
    min_count=100,
    denominator_lag_months=1,
    counts_fraud_reports=False,
)

HECM = Programme(
    key="mastercard_hecm",
    name="Mastercard HECM",
    network=Network.MASTERCARD,
    ratio_threshold=0.030,
    min_count=300,
    denominator_lag_months=1,
    counts_fraud_reports=False,
)

DEFAULT_PROGRAMMES: tuple[Programme, ...] = (VAMP, ECM, HECM)
