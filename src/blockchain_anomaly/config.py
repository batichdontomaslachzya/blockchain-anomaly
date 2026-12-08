"""External data source configuration."""

import os
from pathlib import Path


def data_root() -> Path:
    """Resolve the configured existing data directory without modifying it."""
    value = os.environ.get("BLOCKCHAIN_ANOMALY_DATA_ROOT", "").strip()
    if not value:
        raise ValueError("Set BLOCKCHAIN_ANOMALY_DATA_ROOT to an existing data directory")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path
