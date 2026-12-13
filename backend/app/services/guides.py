import json
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize


@lru_cache(maxsize=1)
def ptit_guides() -> dict[str, list[str]]:
    path = Path(__file__).resolve().parents[1] / "data" / "ptit_guides.json"
    return json.loads(path.read_text(encoding="utf-8"))


def steps_for_label(label: str) -> list[str]:
    return ptit_guides().get(normalize("NFC", label), [])
