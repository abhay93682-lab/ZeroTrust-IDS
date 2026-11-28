# ZeroTrust-IDS

**An AI-based intrusion detection system for Zero Trust security.** Every network connection is scored by a
hybrid detector and mapped to a Zero Trust access decision: **ALLOW**, **STEP-UP (MFA)** or **BLOCK**.

**Live dashboard:** https://zerotrust-ids-abhay.streamlit.app

## How it works

| Stage | What happens |
|---|---|
| Features | 41 NSL-KDD traffic features → one-hot `protocol_type` / `service` / `flag`, signed log-scaling and standardization of the rest |
| Known attacks | XGBoost classifier |
| Unfamiliar behaviour | Autoencoder trained **only on normal traffic**; anomaly score = how unusual its reconstruction error is compared with normal validation traffic |
| Zero Trust policy | XGBoost p ≥ 0.5 → **STEP-UP**, p ≥ 0.9 → **BLOCK**; autoencoder above the 90th percentile of normal validation traffic → **STEP-UP**. The autoencoder can ask for MFA but never blocks on its own: an anomaly is a reason to verify, not proof of an attack. |
| Explanation | XGBoost TreeSHAP contributions for each connection |

Five classifiers are compared as baselines: Logistic Regression, Random Forest, linear SVM, XGBoost and an MLP.
All thresholds come from a validation split of the **training** data; the test sets are used only once, for the
reported numbers.

## Results

**NSL-KDD** — test set of 22,544 connections, including 3,750 from 17 attack types that never appear in training.

| Policy | Attacks detected (MFA or block) | Unseen attack types detected | Attacks passed straight through | Wrongful blocks | Normal users asked for MFA | F1 |
|---|---|---|---|---|---|---|
| XGBoost only | 66.1% | 38.8% | 33.9% | 2.6% | 0.2% | 0.786 |
| **Hybrid (XGBoost + Autoencoder)** | **93.9%** | **83.2%** | **6.1%** | **2.6%** | 9.3% | **0.926** |

The autoencoder more than doubles detection of unseen attack types (38.8% → 83.2%) and lifts rare families
(U2R 7.0% → 95.5%, R2L 6.5% → 76.2%) without adding a single wrongful block. The price is extra MFA prompts:
9.3% of legitimate connections are asked to verify, against 0.2% for XGBoost alone.

**UNSW-NB15** — 175,341 test connections, 9 attack families: the hybrid detects 88.1% of attacks (XGBoost alone 86.2%)
with 0.8% wrongful blocks; best single classifier F1 0.927 (Random Forest), XGBoost ROC-AUC 0.986. On this dataset the
autoencoder adds less and asks 16.8% of normal connections for MFA, so F1 drops from 0.921 to 0.897.

Five classifiers on NSL-KDD (threshold 0.5): MLP F1 0.807, XGBoost 0.786, Random Forest 0.751, Logistic Regression
0.732, linear SVM 0.731.

Full tables (all models, per attack family, top SHAP features, UNSW-NB15): [`results/RESULTS.md`](results/RESULTS.md).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                      # policy unit tests + end-to-end run on synthetic data
```

Download the datasets (both public on Kaggle):

- NSL-KDD — `KDDTrain+.txt`, `KDDTest+.txt` (Kaggle: `hassan06/nslkdd`)
- UNSW-NB15 — `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` (Kaggle: `mrwellsdavid/unsw-nb15`)

```bash
python run.py --nsl path/to/nslkdd --unsw path/to/unsw-nb15   # ~15 min on a laptop CPU
streamlit run app.py                                          # security console
```

`run.py` writes `results/results.json`, `results/RESULTS.md` and the model bundle `models/ztids_nslkdd.joblib`
used by the dashboard.

## Dashboard

- **Overview** — headline numbers and the three decision lanes.
- **Inspect Connection** — pick a real test connection (including attack types never seen in training) or upload a
  CSV; see the verdict, both detector gauges and the SHAP reasons.
- **Policy Lab** — move the thresholds and watch detection, pass-through and wrongful blocks change on all 22,544
  NSL-KDD test connections.
- **Evaluation** — every table from the run, for both datasets.

## Project layout

```
ztids/      data loaders, feature pipeline + models, Zero Trust policy and metrics
run.py      training, evaluation, results and model bundle
dashboard/  Streamlit security console (pages, theme, scoring)
tests/      unit tests and a synthetic end-to-end run
```

Research prototype on public benchmark datasets — not a production security control.
