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

## Data quality analysis

Install the optional analysis dependencies when needed (or use an existing local
Python environment with the pinned versions):

```sh
python -m pip install -e ".[analysis]"
python -m blockchain_anomaly.data_analysis --normalized "NORMALIZED_ROOT" --controls "CONTROLS_ROOT"
```

Set `BLOCKCHAIN_ANOMALY_DATA_ROOT` as above. Replace the two placeholder paths
with actual directories relative to that root:
the normalized root contains `main`, `quarantine`, `meteora`, and `solarchive`;
the controls root contains the matched `phishing.jsonl` and `sandwich.jsonl`.
The analysis streams raw records, verifies publisher part hashes and input
fingerprints, and writes aggregate CSV/JSON and PNG charts to the ignored
`results/data_analysis/` directory. It does not construct graphs or train models.
RPC caches from independent test data are reported separately and excluded
from primary eligibility counts.
