# Privacy-Preserving Intrusion Detection with a Liquid Neural Network for Zero Trust Security

This repository extends the Zero Adaptive Trust (ZAT) liquid neural network (LNN) intrusion detector of
Soni et al. (2026) with **privacy**: federated learning (FedAvg) and record-level differential privacy (DP-SGD).
All experiments use the original CICIDS2017 data with its natural class distribution.
No SMOTE, oversampling, undersampling or synthetic records are used.

**Scope.** The paper and the results below cover privacy only. Explainability (SHAP) code from an earlier stage of the project is kept in `src/`, but it is a separate piece of work and no explainability result is claimed here.

## Models compared

| Model | Training | Normalization / dropout | DP-SGD |
|---|---|---|---|
| A | Centralized | BatchNorm + dropout | No |
| B | FedAvg, 5 non-IID clients | BatchNorm + dropout | No |
| C | FedAvg, 5 non-IID clients | LayerNorm, no dropout | No |
| D | FedAvg, 5 non-IID clients | LayerNorm, no dropout | Yes (only model with a formal DP guarantee) |

The LNN architecture is the same in all four (89,474 parameters, 70 input features).
DP-SGD: Poisson sampling, clipping norm C = 1.0, noise multiplier sigma = 1.0, delta = 1e-6, 1,000 steps per client.
Worst-client epsilon: 1.9003 (RDP accountant), 1.5521 (PLD accountant), per flow record.

## Main results (five seeds, test set of 370,459 flows, threshold 0.5, mean ± 95% CI)

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| A | 0.9775 ± 0.0025 | 0.9109 ± 0.0085 | 0.9634 ± 0.0244 | 0.9363 ± 0.0081 | 0.0196 ± 0.0025 | 0.9977 ± 0.0005 |
| B | 0.9642 ± 0.0018 | 0.9705 ± 0.0130 | 0.8172 ± 0.0140 | 0.8872 ± 0.0063 | 0.0052 ± 0.0024 | 0.9943 ± 0.0014 |
| C | 0.9676 ± 0.0020 | 0.9574 ± 0.0429 | 0.8520 ± 0.0508 | 0.9004 ± 0.0100 | 0.0083 ± 0.0091 | 0.9959 ± 0.0005 |
| D (private) | 0.9506 ± 0.0063 | 0.8954 ± 0.0772 | 0.8145 ± 0.0584 | 0.8504 ± 0.0141 | 0.0210 ± 0.0171 | 0.9874 ± 0.0022 |

Privacy costs detection quality: F1 of D is 0.086 below A.
A membership-inference audit (LiRA) gives AUC about 0.50 for both C and D, so it does **not** show that DP-SGD reduced leakage; the privacy of D rests on its formal epsilon.
Latency was measured on one laptop CPU thread, not on controller hardware.

## Data split

The pooled data is split into train / validation / test with identical (raw or float32) feature vectors kept in one split, so no model input appears in two splits. No records with conflicting labels were deleted. Details: `revision/results/clean_split_report.json`.
The MinMax scaler is fitted once on the training split only.

## Setup

```
python -m venv venv
venv\Scripts\activate          (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Data (not included)

CICIDS2017 is not stored here (size and licence). Download the CSV files from
https://www.unb.ca/cic/datasets/ids-2017.html and put them in `data/CICIDS2017/`.

## Reproduce (folder `revision/`)

Scripts are numbered in run order (see each script's header for arguments):

| Script | Purpose |
|---|---|
| `01_audit_data.py` | Audit duplicates and conflicting labels |
| `02_build_clean_split.py` | Clean train / validation / test split, scaler |
| `03_make_clients.py` | Five non-IID clients |
| `04_train_A_seed.py`, `05_federated_seed.py` | Train A (centralized) and B, C, D (federated) for one seed |
| `06_evaluate_model.py`, `07_aggregate.py` | Metrics per seed, mean and 95% CI |
| `08` to `11` | Test-set variants, model mapping and data verification checks |
| `12_lira_shadows.py`, `13_lira_attack.py` | Membership-inference audit |
| `14_edge_cost.py` | Inference cost on CPU |
| `15_threshold_sweep.py` | Thresholds 0.1 to 0.9 |

Run models A to D for all five seeds (many hours, safe to stop and restart), then aggregate:

```
revision\run_all.bat
```

Results are in `revision/results/`, trained models in `revision/models/`, privacy audit in `revision/mia/`.
The earlier single-seed code and results (`src/`, `outputs/`) are kept unchanged for reference; they use an earlier split and are not the numbers reported above.

## Known limitations

- Five simulated non-IID clients on one machine, one dataset (CICIDS2017), no secure aggregation.
- One privacy setting (sigma = 1, C = 1) was evaluated; the private model loses detection quality and its validation-selected threshold is unstable.
- The membership-inference audit used few shadow models (8 for C, 6 for D) and the model without noise was also at chance.
- Cost was measured on a laptop CPU; communication overhead was not measured.

## Reference

A. Soni, S. K. Nanda, P. K. Sahoo, A. K. Samantaray and G. Panda, "A dynamic liquid neural network based intrusion
detection for zero trust systems," *Discover Computing*, vol. 29, Art. no. 170, 2026, doi: 10.1007/s10791-026-10072-6.
