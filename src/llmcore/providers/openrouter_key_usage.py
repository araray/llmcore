"""Normalize OpenRouter's current-key response to credential-free usage data."""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

_USD_FIELDS = (
    "limit", "limit_remaining", "usage", "usage_daily", "usage_weekly", "usage_monthly",
    "byok_usage", "byok_usage_daily", "byok_usage_weekly", "byok_usage_monthly",
)
_RESET_INTERVALS = ("daily", "weekly", "monthly", "lifetime")
_BUDGET_SCOPES = ("key", "member", "workspace", "organization")


def _amount(value: Any, *, signed: bool = False) -> str | None:
    if type(value) not in (int, Decimal):
        return None
    amount = Decimal(value)
    if (not amount.is_finite() or (not signed and amount < 0)
            or amount.copy_abs() >= Decimal("1e24") or amount.as_tuple().exponent < -24):
        return None
    return format(amount, "f")


def _timestamp(value: Any) -> str | None:
    if not isinstance(value, str) or not 20 <= len(value) <= 40:
        return None
    try:
        point = datetime.fromisoformat(value)
        return point.astimezone(timezone.utc).isoformat() if point.tzinfo else None
    except (ValueError, OverflowError):
        return None


def _effective_budget(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    budget: dict[str, Any] = {}
    for key in ("limit_usd", "remaining_usd", "spend_usd"):
        if (amount := _amount(value.get(key), signed=key == "remaining_usd")) is not None:
            budget[key] = amount
    if not budget:
        return {}
    if (scope := value.get("scope")) in _BUDGET_SCOPES:
        budget["scope"] = scope
    if (interval := value.get("reset_interval")) in _RESET_INTERVALS:
        budget["reset_interval"] = interval
    if (reset := _timestamp(value.get("resets_at"))) is not None:
        budget["resets_at"] = reset
    if type(include := value.get("include_byok")) is bool:
        budget["include_byok"] = include
    return budget


def key_usage(payload: Any) -> dict[str, Any]:
    """Keep numeric observations, explicit null caps, and documented classifications."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return {}
    report: dict[str, Any] = {}
    for key in _USD_FIELDS:
        if (amount := _amount(data.get(key), signed=key == "limit_remaining")) is not None:
            report[key] = amount
    for key in ("limit", "limit_remaining"):
        if key in data and data[key] is None:
            report[key] = None
    if "limit_reset" in data and (data["limit_reset"] is None or data["limit_reset"] in _RESET_INTERVALS):
        report["limit_reset"] = data["limit_reset"]
    if type(include := data.get("include_byok_in_limit")) is bool:
        report["include_byok_in_limit"] = include
    if budget := _effective_budget(data.get("effective_budget")):
        report["effective_budget"] = budget
    free = data.get("free_model_daily_requests")
    if isinstance(free, dict):
        counts = {key: free[key] for key in ("used", "remaining", "limit")
                  if type(free.get(key)) is int and 0 <= free[key] < 2**63}
        if counts:
            report["free_model_daily_requests"] = counts
    return report
