"""Repository and data path resolution for SpikeGCF.

All relative paths in configs resolve against the repository root unless they
point at raw feature data, which resolves against ``DATA_ROOT`` (override with
the ``SPIKEGCF_DATA`` environment variable).
"""
import os
from pathlib import Path

# spikegcf/paths.py -> repository root
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(os.environ.get("SPIKEGCF_DATA", REPO_ROOT / "data" / "raw"))


def resolve_repo(path: str | os.PathLike) -> Path:
    """Resolve a config-relative path against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def data_path(dataset: str, *parts: str) -> Path:
    """Return the raw-feature folder for ``dataset`` under DATA_ROOT."""
    return DATA_ROOT / dataset / Path(*parts)
