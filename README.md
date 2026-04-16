# CSE-CIC-IDS2018 Port-443 Flow Classification Experiment

Binary detection of malicious port-443 flows using CICFlowMeter-extracted
payload-free flow and packet-timing metadata from the CSE-CIC-IDS2018 dataset.

Three model families are compared: Logistic Regression, Random Forest, and
Neural Network (MLP). Evaluation uses a day-based holdout split, out-of-fold
threshold tuning, bootstrap confidence intervals, calibration analysis,
permutation importance, attack-category error analysis, sampling robustness
testing, and pairwise significance tests.

## Prerequisites

- Python 3.10+
- AWS CLI (for downloading the dataset)

## 1. Download the dataset

The dataset is about 7GB on disk

```bash
pip install awscli          # if not already installed
mkdir -p data/cse
cd data/cse
aws s3 sync --no-sign-request \
  "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" ./
cd ../..
```

This downloads the CICFlowMeter-processed CSV files into `data/cse/`.

## 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## 3. Run the experiment

From the project root (the directory containing this README):

```bash
python -m cse.src.main
```

Results (CSV files, plots, and an experiment report) are written to `cse/results/`.

## Configuration

Key parameters can be found in `cse/src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PORT_FILTER` | 443 | Destination port used to filter flows |
| `TEST_SOURCE_FILES` | Wednesday-28-02-2018 CSV | Day-based holdout test file(s) |
| `CV_SPLITS` | 5 | Number of cross-validation folds |
| `BOOTSTRAP_ITERATIONS` | 200 | Bootstrap resampling iterations |
| `SAMPLING_RATES` | 1.0, 0.5, 0.25, 0.1 | Training subsample fractions for robustness test |
| `RANDOM_STATE` | 42 | Global random seed |

Override the test source files via the `CSE_TEST_SOURCE_FILES` environment variable
(comma-separated file names).


## Pre-computed results

The `cse/results/` directory contains CSV outputs from a completed run, including
model comparison tables, bootstrap confidence intervals, classification reports,
permutation importances, calibration curves, attack-category analyses, and
sampling robustness summaries.
