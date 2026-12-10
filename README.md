# Privacy-Preserving Intrusion Detection with a Liquid Neural Network for Zero Trust Security

This repository extends the Zero Adaptive Trust (ZAT) liquid neural network (LNN) intrusion detector of
Soni et al. (2026) with **privacy** (federated learning + differential privacy) and **explainability** (SHAP).
All experiments use the original, imbalanced CICIDS2017 data. No SMOTE, oversampling, undersampling or synthetic records are used.

## What is in this repository

1. **Base model.** Our implementation of the ZAT LNN (`src/lnn_model.py`, `src/train_lnn.py`), 89,474 parameters.
2. **Limitation 1: privacy.** FedAvg over 5 non-IID clients and DP-SGD inside every client, with privacy accounting
   (RDP and PLD) in `src/federated_lnn.py`.
3. **Limitation 2: explainability.** SHAP explanations of the centralized model (A) and the private model (D), plus
   faithfulness, stability and agreement checks (`src/explain_shap.py`, `src/evaluate_explanations.py`).

## Main results (common test set of 378,355 flows, threshold 0.5, single run)

| Model | Accuracy | Precision | Recall | F1 | FPR | PR-AUC | ROC-AUC | ε | δ |
|---|---|---|---|---|---|---|---|---|---|
| A. Centralized LNN (original) | 95.92% | 0.955 | 0.796 | 0.868 | 0.0076 | 0.9646 | 0.9908 | N/A | N/A |
| B. Federated LNN (FedAvg) | 96.57% | 0.968 | 0.824 | 0.890 | 0.0055 | 0.9724 | 0.9934 | N/A | N/A |
| C. Federated, same architecture as D, no DP | 96.99% | 0.903 | 0.920 | 0.912 | 0.0200 | 0.9811 | 0.9958 | N/A | N/A |
| **D. Federated + DP-SGD** | **97.89%** | **0.917** | **0.962** | **0.939** | **0.0177** | **0.9980** | **0.9910** | **1.907** | **1e-6** |

ε is the RDP value (1.560 with the tighter PLD accountant), record-level, for the worst client.
Full tables, including thresholds 0.1 to 0.9, are in `outputs/dp_results/`.

## Setup

```
python -m venv venv
venv\Scripts\activate          (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Data (not included)

CICIDS2017 is not stored here (size and licence). Download the eight CSV files from the Canadian Institute for
Cybersecurity page https://www.unb.ca/cic/datasets/ids-2017.html and put them in `data/CICIDS2017/`.

## Reproduce

```
# data preparation
python src/preprocess.py
python src/scale_data.py
python src/create_federated_clients.py

# centralized baseline (model A)
python src/train_lnn.py
python src/evaluate_lnn.py

# federated models B, C and D (D takes about 1.9 hours on a CPU)
python src/federated_lnn.py --mode fl    --partition noniid --rounds 20 --tag _r20
python src/federated_lnn.py --mode fl    --partition noniid --norm layer --no_dropout --rounds 20 --tag _same_arch_r20
python src/federated_lnn.py --mode fl_dp --partition noniid --sigma 1.0 --no_dropout --rounds 20

# tables, privacy attack and verification
python src/evaluate_privacy_thresholds.py
python src/membership_inference.py --models fl_noniid_r20 fl_dp_noniid
python src/verify_dp.py
python src/verify_accounting.py
python src/diagnose_dp.py
python src/check_split_overlap.py

# explainability
python src/explain_shap.py
python src/explain_shap.py --seed 43 --out xai_v2_seed43
python src/evaluate_explanations.py --replicate xai_v2_seed43

# paper figures
python src/make_paper_figures.py
python src/make_paper_diagrams.py
```

## Known limitations

- Every model was trained once (seed 42), so differences of about 0.01 to 0.02 are not reliable.
- The centralized model had a much larger training budget than the federated models.
- One privacy level (ε = 1.907, δ = 1e-6) was evaluated; the guarantee is per flow record, per client.
- The private model needs LayerNorm instead of BatchNorm and no dropout, and it misses about one attack in five.
- Only CICIDS2017 was used, with simulated non-IID clients on one machine and no secure aggregation.

## Reference

A. Soni, S. K. Nanda, P. K. Sahoo, A. K. Samantaray and G. Panda, "A dynamic liquid neural network based intrusion
detection for zero trust systems," *Discover Computing*, vol. 29, Art. no. 170, 2026, doi: 10.1007/s10791-026-10072-6.
