"""Evaluation scaffold. It intentionally does not claim unmeasured results."""
import json
from pathlib import Path


def load_cases():
    return json.loads((Path(__file__).parent / "test_cases.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    print(f"Loaded {len(load_cases())} cases. Run audio experiments after Phase 4 TTS integration.")
