# Results

All numbers are produced by `run.py`; the test files are used only for these final numbers.
Policies: **XGBoost only** — STEP-UP at p ≥ 0.5, BLOCK at p ≥ 0.9. **Autoencoder only** — thresholds at the
90th / 97th percentile of normal validation traffic. **Hybrid** — XGBoost rules plus an autoencoder STEP-UP
at the 90th percentile of normal validation traffic (the autoencoder can challenge, never block).
Raw output: [`results.json`](results.json).

## NSL-KDD

Train 100,778 · validation 25,195 · test 22,544 connections · 121 features after encoding.

Test-only attack types (17, 3,750 connections): apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint, sendmail, snmpgetattack, snmpguess, sqlattack, udpstorm, worm, xlock, xsnoop, xterm.

### Classifiers (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Unseen-attack detection |
|---|---|---|---|---|---|---|
| Logistic Regression | 74.54% | 0.9131 | 0.6108 | 0.7320 | 0.7966 | 26.1% |
| Random Forest | 76.80% | 0.9676 | 0.6130 | 0.7505 | 0.9616 | 23.8% |
| SVM (linear, calibrated) | 74.49% | 0.9127 | 0.6102 | 0.7314 | 0.7873 | 26.6% |
| XGBoost | 79.51% | 0.9696 | 0.6607 | 0.7859 | 0.9697 | 38.8% |
| Neural Network (MLP) | 80.53% | 0.9278 | 0.7135 | 0.8066 | 0.9208 | 44.3% |

### Zero Trust policy (ALLOW / STEP-UP / BLOCK)

| Policy | Detection (STEP-UP or BLOCK) | Unseen-attack detection | Attacks passed through | Wrongful blocks | Normal users asked for MFA | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost only | 66.1% | 38.8% | 33.9% | 2.6% | 0.2% | 0.7859 | 0.9697 |
| Autoencoder only | 93.8% | 83.2% | 6.2% | 3.9% | 7.9% | 0.9252 | 0.9624 |
| Hybrid (XGBoost + Autoencoder) | 93.9% | 83.2% | 6.1% | 2.6% | 9.3% | 0.9255 | 0.9671 |

Detection by attack category:

| Category | n | XGBoost only | Hybrid |
|---|---|---|---|
| DoS | 7,458 | 87.0% | 98.4% |
| Probe | 2,421 | 74.3% | 100.0% |
| R2L | 2,754 | 6.5% | 76.2% |
| U2R | 200 | 7.0% | 95.5% |

Top features by mean |SHAP| (XGBoost):

`src_bytes`, `dst_host_srv_count`, `dst_bytes`, `count`, `dst_host_same_src_port_rate`, `dst_host_rerror_rate`, `dst_host_same_srv_rate`, `service_private`, `dst_host_count`, `dst_host_diff_srv_rate`

## UNSW-NB15

Train 65,865 · validation 16,467 · test 175,341 connections · 190 features after encoding.

### Classifiers (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Unseen-attack detection |
|---|---|---|---|---|---|---|
| Logistic Regression | 88.61% | 0.9879 | 0.8430 | 0.9097 | 0.9812 | — |
| Random Forest | 90.59% | 0.9877 | 0.8726 | 0.9266 | 0.9833 | — |
| SVM (linear, calibrated) | 89.08% | 0.9865 | 0.8512 | 0.9139 | 0.9803 | — |
| XGBoost | 89.87% | 0.9882 | 0.8615 | 0.9205 | 0.9856 | — |
| Neural Network (MLP) | 89.67% | 0.9894 | 0.8574 | 0.9187 | 0.9849 | — |

### Zero Trust policy (ALLOW / STEP-UP / BLOCK)

| Policy | Detection (STEP-UP or BLOCK) | Unseen-attack detection | Attacks passed through | Wrongful blocks | Normal users asked for MFA | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost only | 86.2% | — | 13.8% | 0.8% | 1.4% | 0.9205 | 0.9856 |
| Autoencoder only | 76.9% | — | 23.1% | 5.2% | 11.4% | 0.8331 | 0.8243 |
| Hybrid (XGBoost + Autoencoder) | 88.1% | — | 11.9% | 0.8% | 16.8% | 0.8973 | 0.9009 |

Detection by attack category:

| Category | n | XGBoost only | Hybrid |
|---|---|---|---|
| Analysis | 2,000 | 72.8% | 78.8% |
| Backdoor | 1,746 | 98.3% | 99.3% |
| DoS | 12,264 | 97.7% | 98.5% |
| Exploits | 33,393 | 96.5% | 97.4% |
| Fuzzers | 18,184 | 22.5% | 32.2% |
| Generic | 40,000 | 99.9% | 99.9% |
| Reconnaissance | 10,491 | 98.8% | 99.2% |
| Shellcode | 1,133 | 79.4% | 80.4% |
| Worms | 130 | 96.9% | 96.9% |

Top features by mean |SHAP| (XGBoost):

`sttl`, `ct_dst_src_ltm`, `ct_dst_sport_ltm`, `sbytes`, `smean`, `service_dns`, `service_-`, `proto_udp`, `dbytes`, `ct_srv_dst`

