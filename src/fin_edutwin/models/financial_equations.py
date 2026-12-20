"""Accounting identities for institutional financial facts.

All formulas are transparent and deterministic. Each institution-term's risk score is a
monotone combination of operating_margin, liquidity_ratio, and revenue_volatility — so the
label is *derived* from observable features, which prevents target-leakage concerns only if
we are careful to exclude the risk score from feature sets used to predict it.
"""

from __future__ import annotations

import numpy as np


def operating_margin(total_revenue: np.ndarray, total_expenditure: np.ndarray) -> np.ndarray:
    """(revenue - expenditure) / revenue. Safe against zero."""
    return (total_revenue - total_expenditure) / np.maximum(total_revenue, 1.0)


def liquidity_ratio(cash_like_assets: np.ndarray, short_term_liabilities: np.ndarray) -> np.ndarray:
    return cash_like_assets / np.maximum(short_term_liabilities, 1.0)


def financial_risk_score(operating_margin_v: np.ndarray,
                         liquidity_ratio_v: np.ndarray,
                         revenue_volatility_v: np.ndarray) -> np.ndarray:
    """Monotone in the *wrong* direction for margin/liquidity, right direction for volatility.

    Normalized to [0, 1] via clipped linear aggregation.
    """
    # Higher margin → lower risk. Higher liquidity → lower risk. Higher volatility → higher risk.
    margin_term = np.clip(-operating_margin_v * 2.5, -1.0, 1.0)      # 0.4 margin → -1
    liquidity_term = np.clip((1.5 - liquidity_ratio_v), -1.0, 1.0)   # 1.5 ratio → 0
    volatility_term = np.clip(revenue_volatility_v * 2.0, -1.0, 1.0)
    raw = 0.5 * margin_term + 0.3 * liquidity_term + 0.2 * volatility_term
    return 1.0 / (1.0 + np.exp(-2.0 * (raw + 0.2)))  # logistic → [0,1]