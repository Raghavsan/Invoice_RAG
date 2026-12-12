from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import DEFAULT_WORK_DIR
from invoice_rag.storage.duplicates import flag_duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag likely duplicate parsed invoices.")
    parser.add_argument("--parsed-dir", type=Path, default=DEFAULT_WORK_DIR / "parsed")
    args = parser.parse_args()

    duplicates = flag_duplicates(args.parsed_dir)
    print(f"duplicate_groups={len(duplicates)}")
    for fingerprint, paths in duplicates.items():
        print(f"{fingerprint}\t{len(paths)}")
        for path in paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()

