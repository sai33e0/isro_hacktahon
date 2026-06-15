"""JSON report writer matching the ISRO PS-7 expected output schema."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .pipeline import PipelineResult


def write_json(result: PipelineResult, path: Union[str, Path]) -> None:
    """Write the canonical JSON report to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_json_dict()
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
