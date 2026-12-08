# Blockchain Anomaly

Research on detecting phishing transactions and sandwich episodes in Solana using
established graph analysis, statistics and machine learning on real and synthetic data.
No detection methods or experimental results are implemented yet.

## Setup

Python 3.11 or later:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## Layout

- `src/blockchain_anomaly/`: Python package and data configuration.
- `tests/`: automated tests.
- `.github/`: pull request checks and template.
- `.local/REPORT.md`: ignored local work report.

## Existing data

Set `BLOCKCHAIN_ANOMALY_DATA_ROOT` to an existing data directory. For example,
from this repository in PowerShell:

```powershell
$env:BLOCKCHAIN_ANOMALY_DATA_ROOT = (Resolve-Path ../outputs/blockchain-anomaly/data).Path
python -c "from blockchain_anomaly.config import data_root; print(data_root())"
```

The configuration resolves an existing directory only; it does not copy, modify or
download any data. Review provenance, license, labels and split independence before use.
