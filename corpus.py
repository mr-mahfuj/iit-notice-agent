"""Loads the notice corpus (a JSON file) and reports its version and hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Corpus:
    version: str
    sha256: str
    notices: list


def load_corpus(path) -> Corpus:
    """Read the corpus fresh from disk. Called once per trial so no state leaks between trials."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    return Corpus(
        version=data["corpus_version"],
        sha256=hashlib.sha256(raw).hexdigest(),
        notices=data["notices"],
    )
