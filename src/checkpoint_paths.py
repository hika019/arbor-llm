"""Checkpoint references shared by training and reference inference.

POSIX references remain directory symlinks. Windows uses a small versioned
pointer file so saving does not require administrator/developer-mode privileges.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

REFERENCE_FORMAT = "arbor.checkpoint-reference.v1"
REFERENCE_NAMES = ("latest", "best", "final")


def resolve_checkpoint_reference(path: Path) -> Path:
    path = Path(path)
    if path.name in REFERENCE_NAMES and path.is_file() and not path.is_symlink():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid checkpoint reference: {path}") from exc
        target = data.get("target") if isinstance(data, dict) else None
        if not isinstance(data, dict) or data.get("format") != REFERENCE_FORMAT or not isinstance(target, str) or not re.fullmatch(r"step_\d{10}", target):
            raise ValueError(f"Invalid checkpoint reference target: {path}")
        return (path.parent / target).resolve()
    return path.resolve()
