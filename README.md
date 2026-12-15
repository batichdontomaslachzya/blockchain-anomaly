# Blockchain Anomaly

Research software for evaluating the contribution of graph representations to
anomaly detection in blockchain networks. The experiments use real Solana
transactions and a controlled offline simulator, comparing established graph
methods and machine-learning models rather than proposing a new classifier.

## Research scope

- Normalize transactions, instructions, accounts, transfers and program calls;
  construct directed, weighted, heterogeneous and temporal graphs.
- Compare transaction-level, graph and combined numerical features, including
  redundancy analysis and the contribution of individual feature groups.
- Evaluate logistic regression, random forest, CatBoost, XGBoost and LightGBM,
  Weisfeiler–Lehman (WL) subtree representations, and classical novelty detectors.
- Study unseen signers, incomplete observations, synthetic-to-real transfer,
  sandwich episodes and the limits of inferring intent from on-chain behavior.

## Selected experimental results

The following selected results summarize the research manuscript and frozen comparisons.
The real test cohort contains 1,431 transactions, including 116 positive labels.
AP denotes average precision; F1 is reported at thresholds selected on validation.

| Configuration | AP | F1 |
| --- | ---: | ---: |
| Logistic regression, baseline | 0.7743 | 0.8171 |
| Logistic regression, combined features | 0.9260 | 0.8207 |
| LightGBM, baseline | 0.9650 | 0.8655 |
| WL + SVM | 0.9740 | 0.9270 |
| WL + CatBoost | 0.9590 | 0.9427 |
| PCA reconstruction residual, combined | 0.8371 | 0.6735 |

Graph features improved several models on real observations, but did not show a
consistent advantage on synthetic scenarios. Transfer between domains was unstable.
In the real sandwich experiment (72 episodes with available structural information),
a signer-based structural rule detected more labeled episodes than the tested ML models.

These are retrospective research results, not production detection guarantees.
Real control transactions are not independently verified negatives; identical on-chain
observations may correspond to different intentions. The highest AP and F1 belong
to different configurations.

## Repository layout

All Python modules are under `src/blockchain_anomaly/`.

| Module | Purpose |
| --- | --- |
| `data_analysis`, `normalization` | Data quality and canonical observations |
| `simulation`, `simulation_audit` | Offline simulation, calibration and scenario audits |
| `graph_methods`, `graphs`, `features` | Graph representations and feature extraction |
| `feature_analysis` | Chronological splits, feature selection and statistical analysis |
| `models`, `graph_kernels`, `anomaly_detection` | Classification, WL and novelty detection |
| `sandwich` | Sequence-level evaluation |
| `comparison.py`, `publication` | Frozen-result comparison and scientific figures |

`tests/` contains automated checks. Raw and processed datasets, saved predictions,
model weights, generated figures and local reports are excluded from Git.

## Installation and tests

Python 3.11 is recommended (the research environment used Python 3.11).

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-build-isolation -e ".[research]"
python -m pytest
```

The `research` extra includes the scientific, graph, ML and rendering dependencies.
The smaller `analysis` and `graph` extras remain available for individual components.

## Data and experiment entry points

External data must be obtained separately. See [SolPhishHunter](https://arxiv.org/abs/2505.04094),
the [Solana Sandwich Attack Dataset](https://huggingface.co/datasets/Lioba/solana_sandwich_attack_dataset)
and the [Solana transaction documentation](https://solana.com/developers/docs/core/transactions).
Review source licenses, label provenance and coverage before use.

Set `BLOCKCHAIN_ANOMALY_DATA_ROOT` to an existing external data directory. For example:

```powershell
$env:BLOCKCHAIN_ANOMALY_DATA_ROOT = (Resolve-Path ../external-data).Path
python -m blockchain_anomaly.data_analysis --help
python -m blockchain_anomaly.normalization --help
```

The configuration resolves an existing directory; it does not download or copy data.
The analysis command expects a normalized root (`main`, `quarantine`, `meteora`,
`solarchive`) and a controls root (`phishing.jsonl`, `sandwich.jsonl`), specified
with `--normalized` and `--controls` relative to the configured data directory.

The main experiment interfaces can be inspected without running them:

```sh
python -m blockchain_anomaly.simulation --help
python -m blockchain_anomaly.graphs.experiment --help
python -m blockchain_anomaly.features.experiment --help
python -m blockchain_anomaly.feature_analysis.experiment --help
python -m blockchain_anomaly.models.benchmark --help
python -m blockchain_anomaly.graph_kernels.experiment --help
python -m blockchain_anomaly.anomaly_detection.experiment --help
python -m blockchain_anomaly.sandwich.experiment --help
```

Experiments require their upstream data and artifacts; installing the repository alone
does not recreate the original real-data results. Chronological splits and train-only
preprocessing are used to reduce leakage. Repeated test comparisons are retrospective.

For existing frozen experimental outputs, `python -m blockchain_anomaly.comparison`
consolidates comparable metrics and `python -m blockchain_anomaly.publication`
generates PNG (300 dpi), SVG and a ZIP catalog without fitting models. These commands
require the respective saved inputs under `results/`. Use `--help` for path options.

## References

- Newman, M. E. J. *Networks*, 2nd ed. (2018).
- Kivelä et al. *Multilayer Networks* (2014).
- Holme and Saramäki. *Temporal Networks* (2012).
- Weisfeiler and Lehman. Graph canonical form and the algebra arising from it (1968).
