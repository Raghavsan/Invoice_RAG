from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from invoice_rag.utils import read_json, write_json


def flag_duplicates(parsed_dir: Path) -> dict[str, list[str]]:
    by_fingerprint: dict[str, list[Path]] = defaultdict(list)
    for record_path in sorted(parsed_dir.glob("*/invoice_record.json")):
        record = read_json(record_path, {})
        fingerprint = record.get("duplicate_fingerprint") or ""
        if fingerprint:
            by_fingerprint[fingerprint].append(record_path)

    duplicates: dict[str, list[str]] = {}
    for fingerprint, paths in by_fingerprint.items():
        if len(paths) <= 1:
            continue
        canonical = paths[0]
        duplicates[fingerprint] = [str(path) for path in paths]
        for path in paths[1:]:
            record = read_json(path, {})
            record["duplicate_of"] = str(canonical.parent.name)
            record.setdefault("validation_warnings", []).append("possible_duplicate_invoice")
            write_json(path, record)
    return duplicates

