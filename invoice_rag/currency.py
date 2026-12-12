from __future__ import annotations

import re


CURRENCY_ALIASES = {
    "$": "SGD",
    "S$": "SGD",
    "SG$": "SGD",
    "SGD": "SGD",
    "￥": "JPY_OR_CNY",
    "¥": "JPY_OR_CNY",
    "JPY": "JPY",
    "CNY": "CNY",
    "RMB": "CNY",
    "CN¥": "CNY",
    "₹": "INR",
    "INR": "INR",
    "USD": "USD",
    "US$": "USD",
    "EUR": "EUR",
    "€": "EUR",
    "GBP": "GBP",
    "£": "GBP",
}


def detect_currency_raw(text: str) -> str:
    upper = (text or "").upper()
    for token in sorted(CURRENCY_ALIASES, key=len, reverse=True):
        if token.upper() in upper:
            return token
    return ""


def normalize_currency(currency_raw: str, context: str = "") -> str:
    raw = (currency_raw or "").strip()
    if not raw:
        return ""
    normalized = CURRENCY_ALIASES.get(raw.upper()) or CURRENCY_ALIASES.get(raw)
    if normalized == "JPY_OR_CNY":
        ctx = context.upper()
        if re.search(r"\b(JPY|JAPAN|YEN)\b", ctx):
            return "JPY"
        if re.search(r"\b(CNY|CHINA|RMB|YUAN)\b", ctx):
            return "CNY"
        return "UNKNOWN_YEN_SYMBOL"
    return normalized or raw.upper()

