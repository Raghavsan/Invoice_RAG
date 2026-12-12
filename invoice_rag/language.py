from __future__ import annotations

from collections import Counter


SCRIPT_RANGES = [
    ("latin", 0x0000, 0x007F),
    ("cjk", 0x4E00, 0x9FFF),
    ("hiragana", 0x3040, 0x309F),
    ("katakana", 0x30A0, 0x30FF),
    ("hangul", 0xAC00, 0xD7AF),
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("tamil", 0x0B80, 0x0BFF),
    ("thai", 0x0E00, 0x0E7F),
    ("arabic", 0x0600, 0x06FF),
]

SCRIPT_TO_LANGUAGE_HINT = {
    "latin": "en",
    "cjk": "zh",
    "hiragana": "ja",
    "katakana": "ja",
    "hangul": "ko",
    "devanagari": "hi",
    "bengali": "bn",
    "tamil": "ta",
    "thai": "th",
    "arabic": "ar",
}


def detect_scripts(text: str) -> list[str]:
    counts: Counter[str] = Counter()
    for char in text or "":
        code = ord(char)
        if char.isspace() or char.isdigit():
            continue
        for name, start, end in SCRIPT_RANGES:
            if start <= code <= end:
                counts[name] += 1
                break
    return [script for script, _ in counts.most_common()]


def language_hints_from_text(text: str) -> list[str]:
    hints = []
    for script in detect_scripts(text):
        lang = SCRIPT_TO_LANGUAGE_HINT.get(script)
        if lang and lang not in hints:
            hints.append(lang)
    return hints or ["unknown"]

