import importlib

import pytest


def test_import():
    assert importlib.import_module("blockchain_anomaly").__name__ == "blockchain_anomaly"


def test_external_root(tmp_path, monkeypatch):
    from blockchain_anomaly.config import data_root

    monkeypatch.setenv("BLOCKCHAIN_ANOMALY_DATA_ROOT", str(tmp_path))
    assert data_root() == tmp_path.resolve()


def test_missing_root(monkeypatch):
    from blockchain_anomaly.config import data_root

    monkeypatch.delenv("BLOCKCHAIN_ANOMALY_DATA_ROOT", raising=False)
    with pytest.raises(ValueError):
        data_root()


def test_invalid_root(tmp_path, monkeypatch):
    from blockchain_anomaly.config import data_root

    monkeypatch.setenv("BLOCKCHAIN_ANOMALY_DATA_ROOT", str(tmp_path / "missing"))
    with pytest.raises(NotADirectoryError):
        data_root()
