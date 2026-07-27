"""
Regex-based information extractor — Stage 4 (option A).

No external API required.  Works offline with zero cost.
"""

from __future__ import annotations

import re
from .base import BaseExtractor


class RegexExtractor(BaseExtractor):
    """
    Rule-based extractor that applies regular expressions to the OCR text
    to identify common receipt fields.

    Recognised fields: merchant, date, time, items, subtotal, tax, total, currency.
    """

    # ── Pattern library ───────────────────────────────────────────────────────

    _DATE_PATTERNS: list[str] = [
        r'\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b',            # 12/01/2024
        r'\b(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})\b',                   # 2024-01-12
        r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{2,4})\b',
    ]
    _TIME_PATTERN = r'\b(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\b'

    _TOTAL_PATTERNS: list[str] = [
        r'(?:TOTAL\s*DUE|GRAND\s*TOTAL|AMOUNT\s*DUE)\s*[:\$]?\s*(\d[\d,\.]+)',
        r'(?:^|\s)TOTAL\s*[:\$]?\s*(\d[\d,\.]+)',
    ]
    _SUBTOTAL_PATTERN = r'(?:SUB\s*TOTAL|SUBTOTAL)\s*[:\$]?\s*(\d[\d,\.]+)'
    _TAX_PATTERNS: list[str] = [
        r'(?:TAX|GST|VAT|HST|PST)\s*[\d\.%]*\s*[:\$]?\s*(\d[\d,\.]+)',
    ]

    # Matches lines like:  Espresso    1  x  3.50   3.50
    _ITEM_LINE = re.compile(
        r'^(.+?)\s{2,}(\d+)\s+[xX]\s+(\d[\d,\.]+)\s+(\d[\d,\.]+)\s*$'
    )
    # Simpler: name   price  (e.g. "Latte   4.50")
    _ITEM_SIMPLE = re.compile(r'^(.+?)\s{2,}(\d[\d,\.]+)\s*$')

    _CURRENCY_SYMBOLS = {'$': 'USD', '€': 'EUR', '£': 'GBP', '¥': 'JPY', '₫': 'VND'}

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, ocr_results: list[dict], raw_text: str = "") -> dict:
        text = raw_text or "\n".join(r["text"] for r in ocr_results)
        result = self.empty_schema(text)

        result["merchant"] = self._merchant(text)
        result["date"]     = self._first_match(text, self._DATE_PATTERNS)
        result["time"]     = self._match(text, self._TIME_PATTERN)
        result["total"]    = self._amount(text, self._TOTAL_PATTERNS)
        result["subtotal"] = self._amount(text, [self._SUBTOTAL_PATTERN])
        result["tax"]      = self._amount(text, self._TAX_PATTERNS)
        result["items"]    = self._items(text)
        result["currency"] = self._currency(text)

        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _merchant(text: str) -> str | None:
        """The first non-empty, non-numeric line is usually the merchant name."""
        for line in text.splitlines():
            line = line.strip()
            if len(line) > 2 and not line.replace('.', '').replace(',', '').isdigit():
                return line
        return None

    @staticmethod
    def _first_match(text: str, patterns: list[str]) -> str | None:
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _match(text: str, pattern: str) -> str | None:
        m = re.search(pattern, text, re.IGNORECASE)
        return m.group(1) if m else None

    @staticmethod
    def _amount(text: str, patterns: list[str]) -> float | None:
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                try:
                    return float(m.group(1).replace(',', ''))
                except ValueError:
                    continue
        return None
    def _is_amount(self, value):
        return bool(
            re.match(
                r"^\d{1,3}([.,]\d{3})*$",
                value
            )
        )


    def _parse_amount(self, value):
        return int(
            value.replace(".", "")
                .replace(",", "")
        )

    def _items(self, text: str) -> list[dict]:
        lines = [
            l.strip()
            for l in text.splitlines()
            if l.strip()
        ]

        items = []

        ignore = {
            "subtotal",
            "total",
            "bca",
        }

        i = 0

        while i < len(lines) - 1:
            name = lines[i]

            if name.lower() in ignore:
                i += 1
                continue

            price = lines[i + 1]

            if self._is_amount(price):
                items.append({
                    "name": name,
                    "price": price
                })
                i += 2
            else:
                i += 1

        return items

    def _currency(self, text: str) -> str | None:
        for sym, code in self._CURRENCY_SYMBOLS.items():
            if sym in text:
                return code
        return None
