"""Inventory disposition rules shared by replay and prospective scoring."""


def forced_vendor_exit(forecast):
    """Return whether an expired lot is intentionally liquidated to a vendor.

    Old immutable reports identified the policy only by their signal name. New
    forecasts carry the explicit flag so discounted book-prefix trades can be
    held and relisted without changing how those historical reports are scored.
    """
    explicit = forecast.get("vendor_exit_on_expiry")
    if explicit is not None:
        return explicit is True
    return forecast.get("signal") == "isolated undercut"
