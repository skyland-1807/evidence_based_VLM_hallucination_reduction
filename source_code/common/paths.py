# Summary: Resolve Essay project root and source_code root independent of nesting.

"""Locate fixed project folders without hard-coding parents[N] in every script."""

from __future__ import annotations

from pathlib import Path


def source_code_root() -> Path:
    """Return the directory that contains common/, baselines/, evidence_prefix/."""
    return Path(__file__).resolve().parents[1]


def project_root() -> Path:
    """Return the Essay repo root (dataset/, model/, result/)."""
    return Path(__file__).resolve().parents[2]


def ensure_source_on_path() -> Path:
    """Insert source_code onto sys.path so `import common` / packages work.

    Returns:
        The source_code root that was ensured.
    """
    import sys

    root = source_code_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root
