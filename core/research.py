"""Save measured local records only. No subjective scores are invented."""
import json
import os
import tempfile
from pathlib import Path


def save_record(record: dict, directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Internal UUID only: never build a path from user input or test-case ID.
    record_id = record["turn_id"]
    if len(record_id) != 32 or any(c not in "0123456789abcdef" for c in record_id):
        raise ValueError("Invalid record ID")
    path = directory / f"{record_id}.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temp:
        json.dump(record, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp_path = temp.name
    os.replace(temp_path, path)
    return path
