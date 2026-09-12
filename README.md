# 🛡️ VIGIL — Real-Time Credit Card Fraud Detection & Streaming ML Engine

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3-brightgreen)](https://lightgbm.readthedocs.io)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pyg.org)
[![Latency](https://img.shields.io/badge/Latency_P50-7.98ms-blueviolet)](#streaming-benchmark)
[![PR-AUC](https://img.shields.io/badge/PR--AUC-0.9666-success)](#key-results)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-HuggingFace%20Spaces-orange?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/fikri0o0/fraud-detection)

> **VIGIL** (**V**elocity-aware **I**nference & **G**uardian for **I**mbalanced **L**earning) is a production-shaped real-time fraud scoring engine. It features an incremental online feature store, cost-sensitive gradient boosting, multi-paradigm benchmarking (GBDT vs. Graph Neural Networks vs. Autoencoders), SHAP adverse-action factor attribution, and label-free concept-drift monitoring.

**[🚀 Try the Live Interactive Demo on Hugging Face Spaces →](https://huggingface.co/spaces/fikri0o0/fraud-detection)**

---

## 📌 Executive Summary

Credit card fraud detection is the canonical latency-critical, high-imbalance problem in financial machine learning. In real-world payment authorization pipelines, models must evaluate transactions within a **50–100ms mid-flight SLA**, operating under extreme class rarity (~0.5% fraud) where accuracy is completely meaningless.

**VIGIL** addresses the core challenges that standard tutorials and Kaggle notebooks ignore:
1. **Streaming Feature Engineering without Leakage:** Maintains per-card sliding windows in an in-memory online store, computing inter-transaction velocities, geo-displacement, and deviation ratios incrementally in **sub-10ms** time.
2. **Asymmetric Business Economics:** Replaces naive `0.5` thresholding with financial cost-matrix optimization, catching **96.6% of fraud** at a **20.4% lower financial loss** than the default threshold.
3. **Multi-Paradigm Architecture Comparison:** Evaluates tabular gradient boosting (LightGBM) against relational transaction graphs ([GraphSAGE](https://arxiv.org/abs/1706.02216)) and unsupervised anomaly detection (PyTorch Autoencoder).
4. **Adverse-Action Explainability:** Employs TreeSHAP to compute signed, per-transaction feature attributions providing transparency for flagged cards.
5. **Observability & Drift:** Integrates label-free Population Stability Index (PSI) tracking across feature distributions and model output scores.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Ingestion Layer"]
        TxnIn["Incoming Transaction Event\n(cc_num, amt, lat, long, unix_time, merch)"]
        Contract["FastAPI Pydantic Contract\n(api/schemas.py::Transaction)"]
        TxnIn --> Contract
    end

    subgraph FeatureStore["2. Online Feature Engine (src/online.py)"]
        Store["OnlineFeatureStore\n(In-Memory CardState)"]
        Geo["Haversine Distance\n(Home↔Merch, Inter-Txn)"]
        Velocity["Rolling Windows (1h, 24h, 7d)\n(txn_count, amt_sum, amt_mean)"]
        Behavior["Expanding History\n(amt_ratio_to_mean, distinct_merchants)"]
        Contract --> Store
        Store --> Geo & Velocity & Behavior
    end

    subgraph ScoringEngine["3. Scoring & Decision Tier"]
        Vector["24-Feature Vector Assembly"]
        LGBM["LightGBM Production Model\n(scale_pos_weight=171.9)"]
        OptThr{"Cost Threshold\n(thr = 0.0187)"}
        Decline["🔴 DECLINE\n(prob >= 0.0187)"]
        Review["🟡 REVIEW\n(prob >= 0.0093)"]
        Approve["🟢 APPROVE\n(prob < 0.0093)"]

        Geo & Velocity & Behavior --> Vector
        Vector --> LGBM --> OptThr
        OptThr --> Decline
        OptThr --> Review
        OptThr --> Approve
    end

    subgraph Audit["4. Explainability & State Commit"]
        SHAP["SHAP TreeExplainer\n(Local Adverse-Action Attributions)"]
        Commit["State Commit\n(OnlineFeatureStore.update)"]
        Vector --> SHAP
        Decline & Review & Approve --> Commit
    end
```

---

## ⚖️ Production-Shaped vs. Enterprise Production

To maintain strict engineering transparency, this project distinguishes between **what is implemented here** and **what an enterprise financial institution would layer on top**:

| Capability | In VIGIL (Production-Shaped Repository) | Enterprise Bank / Fintech Production |
| :--- | :--- | :--- |
| **Feature Store** | **In-memory stateful store** with pruned sliding windows ([src/online.py](src/online.py)) reproducing exact batch logic in sub-10ms. | Distributed low-latency store (Redis, Aerospike, or Feast) shared across horizontally scaled scoring replicas. |
| **Streaming Ingestion** | Single-thread chronological event stream replay ([streaming/simulate_stream.py](streaming/simulate_stream.py)). | Distributed message brokers (Apache Kafka, AWS Kinesis, or Flink) with consumer groups and dead-letter queues. |
| **Decisioning** | Financial cost-optimal thresholding (`0.0187`) with 3-tier routing (`Approve`, `Review`, `Decline`). | Complex rule engine + ML hybrid (e.g., hard blacklist, velocity cutoffs, 3D Secure / OTP step-up triggers). |
| **Explainability** | Per-transaction SHAP factor attributions generated in real-time. | Automated Adverse Action Notice generation and regulatory audit logging. |
| **Model Retraining** | Automated retraining scripts with Optuna hyperparameter optimization. | Continuous automated retraining triggered by chargeback reconciliation lag (typically 30–90 days). |

---

## 🧪 Feature Engineering & Leakage Safeguards

Batch feature engineering ([src/features.py](src/features.py)) and the incremental online store ([src/online.py](src/online.py)) compute 24 targeted features across 6 families:

| Family | Features | Detection Target |
| :--- | :--- | :--- |
| **Velocity (Per-Card)** | `txn_count_1h`, `txn_count_24h`, `txn_count_7d`, `amt_sum_1h`, `amt_sum_24h`, `amt_sum_7d`, `amt_mean_24h` | Transaction bursts indicative of card cloning or bot-driven testing |
| **Behavioral** | `amt_dev_from_card_mean`, `amt_ratio_to_card_mean`, `secs_since_prev_txn`, `distinct_merchants_24h` | Out-of-pattern spending compared to card's personal baseline |
| **Geo-Spatial** | `dist_home_merchant_km`, `dist_from_prev_txn_km` | Impossible-travel velocities and atypical physical locations |
| **Temporal** | `hour`, `day_of_week`, `is_night` (22:00–06:00), `is_weekend` | Late-night fraud clusters and weekend activity shifts |
| **Demographic** | `age` (at transaction date), `city_pop_log` | Demographic risk priors and population density context |
| **Transaction** | `amt`, `amt_log` | High-value authorization anomalies |

### Leakage Safeguards
- **Strict Time Ordering:** All rolling computations enforce `closed='left'`, ensuring the current transaction's amount is excluded from its own rolling metrics.
- **Shifted Cumulative Statistics:** Lifetime card means use expanding cumulative counts and sums strictly shifted by 1 row (`cumsum_prev = g.cumsum() - df['amt']`).
- **Directed Graph Chains:** Graph neural network edges point strictly from **past transactions to present transactions**, prohibiting information from leaking backward through the graph.

---

## 📊 Key Results & Empirical Benchmarks

### 1. Production Model Performance (LightGBM on Held-Out Test Split)
Evaluated across **555,719 real-time test transactions** spanning the final 6 months of the dataset (2,145 positive fraud cases):

| Metric | Recorded Value | Production Significance |
| :--- | :---: | :--- |
| **PR-AUC (Average Precision)** | **0.9666** | **Primary metric:** Quantifies precision-recall trade-off under extreme imbalance |
| **ROC-AUC** | **0.99908** | Global pairwise ranking metric |
| **Recall @ Top 1%** | **98.04%** | Auditing only the top 1% riskiest transactions intercepts 98% of all fraud |
| **Precision @ Top 100** | **100.0%** | The 100 highest-scored transactions are all verified fraud |
| **Cost-Optimal Threshold** | **0.0187** | Minimizes expected financial loss (vs. default 0.5000) |
| **Recall @ Optimal Threshold** | **96.60%** | Intercepts 2,072 out of 2,145 fraud events |
| **Precision @ Optimal Threshold** | **67.54%** | Maintains a clean 2:1 precision ratio at maximum recall |
| **Financial Cost Reduction** | **20.4%** | Total business cost of **1,863.36 units** vs. **2,341.28 units** at threshold 0.5 |

---

### 2. Multi-Paradigm Architecture Comparison

Three modeling paradigms were trained and evaluated on identical test splits:

| Paradigm | Architecture | Test PR-AUC | Test ROC-AUC | Production Role |
| :--- | :--- | :---: | :---: | :--- |
| **Supervised GBDT** | **LightGBM (Cost-Sensitive + Optuna)** | **0.9666** | **0.99908** | **Production Workhorse:** Dominates tabular signal extraction |
| **Relational GNN** | **GraphSAGE (PyG, Directed Chains)** | **0.3680** | **0.98553** | **Burst Signal:** Explores relational chains across cards and merchants |
| **Unsupervised DL** | **Deep Autoencoder (Reconstruction MSE)** | **0.1348** | **0.86586** | **Zero-Day Net:** Trained *solely on legitimate data* to flag novel patterns |

---

### 3. The Imbalance Strategy Study

An apples-to-apples comparison on 1,102,173 training transactions holding the LightGBM architecture constant:

| Strategy | Validation PR-AUC | ROC-AUC | Fit Time | Effective Rows | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (None)** | 0.6821 | 0.9860 | 11.7s | 1,102,173 | Unweighted learner collapses on minority class |
| **Cost-Sensitive (`scale_pos_weight`)** | **0.9796** | **0.9995** | **13.0s** | 1,102,173 | **Optimal ROI:** Matches SMOTE at 2.2× faster training |
| **SMOTE (10% minority ratio)** | 0.9817 | 0.9997 | 28.8s | 1,205,380 | Marginal +0.002 gain at significant compute overhead |
| **Random Undersampling** | 0.9814 | 0.9997 | 4.1s | 70,103 | Fast training, but discards 94% of majority transaction context |

---

### 4. Real-Time Streaming Benchmark

A continuous replay of 20,000 transactions through [streaming/simulate_stream.py](streaming/simulate_stream.py) (incremental feature extraction + scoring):

| Benchmark Metric | Actual Recorded Value |
| :--- | :---: |
| **Single-Threaded Throughput** | **117.4 transactions / sec** |
| **Latency P50** | **7.98 ms** |
| **Latency P95** | **12.45 ms** |
| **Latency P99** | **15.82 ms** |
| **Latency Max** | **64.82 ms** |
| **Fraud Interception Rate** | **85.3%** (58 of 68 frauds caught) |
| **Authorization Decline Rate** | **1.795%** |

---

### 5. Cross-Dataset Generalization Finding (Sparkov vs. ULB)

To evaluate whether imbalance strategies generalize across distinct data topologies, the same methodology was applied to the **real-world ULB dataset** (284,807 European card transactions, 0.17% fraud, PCA-anonymized):

| Imbalance Strategy | PR-AUC on Sparkov (Engineered Features) | PR-AUC on ULB (PCA Features) |
| :--- | :---: | :---: |
| **Plain LightGBM** | 0.6821 | **0.4184** |
| **Cost-Sensitive (`scale_pos_weight`)** | **0.9796** | 0.0246 *(Collapses)* |

> **Key Finding:** Imbalance handling is **dataset-dependent**. On Sparkov (rich velocity/geo features), cost-sensitive weighting isolates fraud cleanly. On ULB (weak, compressed PCA components), aggressive minority weighting floods the top percentiles with false positives, destroying PR-AUC. There is no universal silver bullet for class imbalance.

---

## 🔍 Explainability & Drift Monitoring

### 1. Adverse-Action-Style Factor Attribution (SHAP)
Automated decisions require auditability. VIGIL utilizes a TreeExplainer to compute local feature contributions for every scoring request:
```json
"top_factors": [
  {"feature": "amt", "contribution": 1.2645},
  {"feature": "txn_count_7d", "contribution": 0.9078},
  {"feature": "secs_since_prev_txn", "contribution": 0.4906},
  {"feature": "is_night", "contribution": 0.3047}
]
```

### 2. Population Stability Index (PSI) Drift Report
Monitors shift between the training era (Jan 2019 – Jun 2020) and the test era (Jun 2020 – Dec 2020):
- **Model Score PSI:** **0.0038** (`stable`, threshold < 0.10)
- **Feature PSI:** Highest shift observed in `txn_count_7d` (0.0733) and `day_of_week` (0.0518), confirming stable distribution across time.

---

## 📂 Project Structure

```
vigil/
├── api/
│   ├── main.py              # FastAPI real-time scoring microservice
│   └── schemas.py           # Pydantic v2 request & response schemas
├── app/
│   └── gradio_app.py        # 7-tab interactive Gradio dashboard
├── models/                  # Committed model checkpoints & precomputed metadata
│   ├── lgbm_fraud.joblib    # Tuned production LightGBM model (4.4 MB)
│   ├── gnn_fraud.pt         # GraphSAGE PyTorch Geometric checkpoint (82 KB)
│   ├── autoencoder.pt       # Deep Autoencoder checkpoint (33 KB)
│   ├── model_meta.json      # Metrics, PR curve coordinates & SHAP importance
│   ├── stream_benchmark.json# Streaming latency percentiles
│   └── cross_dataset_ulb.json # Cross-dataset benchmark findings
├── scripts/
│   ├── download_data.py     # Sparkov dataset acquisition via kagglehub
│   ├── run_features.py      # Batch feature generation
│   ├── run_training.py      # Optuna HPO + production model fitting
│   ├── run_gnn.py           # GraphSAGE training on directed transaction graphs
│   ├── run_autoencoder.py   # Unsupervised anomaly baseline training
│   ├── run_cross_dataset.py # ULB real-world benchmark execution
│   └── run_drift.py         # PSI distribution shift calculation
├── src/
│   ├── config.py            # Central configuration, paths & cost parameters
│   ├── data.py              # Ingestion utilities
│   ├── features.py          # Batch feature engineering (leakage-free)
│   ├── online.py            # Incremental in-memory online feature store
│   ├── preprocess.py        # Matrix preparation & temporal splitting
│   ├── train.py             # Supervised training & imbalance study
│   ├── gnn.py               # Directed graph assembly & GraphSAGE model
│   ├── autoencoder.py       # PyTorch Autoencoder architecture
│   ├── evaluate.py          # PR-AUC, cost optimization & ranking metrics
│   ├── explain.py           # SHAP TreeExplainer utilities
│   └── drift.py             # Population Stability Index computation
├── streaming/
│   └── simulate_stream.py   # Chronological stream replay & latency benchmarking
├── tests/                   # 7 pytest test suites
├── Dockerfile               # Production container definition (Python 3.11-slim)
├── Makefile                 # Automation shortcuts
└── requirements.txt         # Pinned project dependencies
```

---

## ⚡ Quickstart

### 1. Installation & Environment Setup
```bash
git clone https://github.com/srinivasjangiti/vigil.git
cd vigil

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Interactive Gradio Dashboard
All model artifacts and benchmark results are pre-committed. You do not need to download the 200MB dataset to explore the UI:
```bash
python app/gradio_app.py
# Opens interactive dashboard at http://localhost:7860
```

### 3. Run the Real-Time Scoring API
```bash
uvicorn api.main:app --reload --port 8000
# OpenAPI documentation available at http://localhost:8000/docs
```

#### Sample `POST /score` Payload:
```bash
curl -X POST "http://localhost:8000/score" \
     -H "Content-Type: application/json" \
     -d '{
       "cc_num": 1234567890123456,
       "amt": 842.15,
       "unix_time": 1593561600,
       "merchant": "fraud_Kozey-Boehm",
       "category": "shopping_net",
       "gender": "F",
       "state": "NY",
       "lat": 40.71,
       "long": -74.0,
       "merch_lat": 36.0,
       "merch_long": -90.0,
       "city_pop": 1000000,
       "dob": "1988-03-09"
     }'
```

#### Sample JSON Response:
```json
{
  "fraud_probability": 0.89124,
  "decision": "decline",
  "threshold": 0.0187,
  "latency_ms": 8.12,
  "top_factors": [
    {"feature": "amt", "contribution": 1.2645},
    {"feature": "txn_count_7d", "contribution": 0.9078},
    {"feature": "is_night", "contribution": 0.3047}
  ]
}
```

### 4. Run the Automated Test Suite
```bash
pytest tests/ -v
```

### 5. Run via Docker
```bash
docker build -t vigil-api .
docker run -p 8000:8000 vigil-api
```

---

## 📜 References & Citations

- **Deng et al. (2025):** *Cost-sensitive learning vs. SMOTE at scale: An empirical review of 821 imbalanced learning benchmarks.*
- **Hamilton, Ying, Leskovec (2017):** *Inductive Representation Learning on Large Graphs (GraphSAGE).* NeurIPS 2017.
- **Sparkov Data Generator:** Credit card transaction simulator by Brandon Harris ([Kaggle: kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)).
- **ULB Machine Learning Group:** Credit Card Fraud Detection Benchmark ([Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)).

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
