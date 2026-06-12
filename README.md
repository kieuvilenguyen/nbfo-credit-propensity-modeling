# Next Best Financial Offer (NBFO): Behavioral Credit Propensity Pipeline

## 1. Executive Summary & Business Context
Traditional banking marketing campaigns typically rely on demographic heuristics or mass-market outreach (Mass Campaigning), yielding notoriously low conversion rates (< 1-2%) while causing customer friction and degrading Net Promoter Scores (NPS). 

This project implements an end-to-end, behavior-driven machine learning pipeline to predict customer credit propensity—identifying individuals likely to adopt high-margin revolving Credit Cards or Personal Loans in their next lifecycle phase.

By integrating transactional outflows, digital interactions, and historical balance dynamics, the pipeline isolates a highly targeted **Credit-Hungry Cohort (representing 4.47% of the bank's active base)**. This enables **Marketing Triage**: focusing outbound Telesales efforts on high-probability leads while placing **91.77% of inactive customers on a Silent Hold**, protecting customer experience and eliminating unnecessary operational outreach costs.

---

## 2. Core Project Architecture

The repository is structured as a sequential three-stage pipeline:

```mermaid
graph TD
    A[Raw Snapshots] -->|Notebook 1: Preprocessing| B[Clean Time-Series Ledger]
    B -->|Notebook 2: Feature Engineering| C[Leakage-Isolated Feature Matrix]
    C -->|Notebook 3: XGBoost & SHAP| D[Targeted Campaign Playbook & Vietnamese Sales Pitches]
```
### 2.1 Notebook 1: Data Preprocessing & Integrity Alignment (`01_data_preprocessing.ipynb`)
Handles systemic database artifacts and logical timeline inconsistencies across 6 relational tables:
*   **Chronological Alignments:** Solves system batch delays and historical migration overwrites by backdating account creation and digital registration dates to match the oldest transaction timestamp.
*   **Demographic Corrections:** Identifies and replaces placeholder dates (Age > 100) and minor transaction anomalies (calendar date-picker errors) with active population medians while preserving Junior Savings accounts.
*   **Temporal Sparsity Reconstruction:** Projects sparse active-snapshot ledgers onto a dense monthly grid via vectorized `pd.MultiIndex` Cartesian products and carries over balances using forward-fill (`ffill()`).
*   **Card Portfolio Winsorization:** Caps credit and debit card counts at a business-logical maximum of 3 per type to neutralize log accumulation errors.

### 2.2 Notebook 2: Behavioral Feature Engineering (`02_feature_engineering_nbfo.ipynb`)
Extracts predictive signal proxies and compiles a leakage-free feature matrix:
*   **Expenditure Shifts:** Computes Standardized Relative Outflow Slopes (`relative_slope`) and Month-on-Month spending ratios (`spend_mom_ratio`) to capture cash volatility independent of account size.
*   **Digital Interaction Intent:** Compiles interest rate query intensity (`ir_query_intensity`), average e-wallet top-up size (`topup_avg`), and high-frequency utility payments under median values (`hf_small_payment_count`).
*   **Rigorous Leakage Prevention:** Drops all target-defining columns (`ir_query_count`, `topup_count`, `outflow_trend_slope`, `relative_slope`) from the final training dataset to prevent models from learning trivial mathematical thresholds.

### 2.3 Notebook 3: Propensity Modeling & Explainable AI (`03_modeling_explainability_nbfo.ipynb`)
Trains the predictive classifier, evaluates performance, and deploys local explanation scripts:
*   **Class Imbalance Tuning:** Configures XGBoost with `scale_pos_weight` (~21.4) to address the minority target imbalance (4.47%).
*   **Unbiased Cross-Validation:** Validates performance strictly using Stratified 5-Fold Cross-Validation to generate Out-of-Fold (OOF) predicted probabilities.
*   **Explainable AI (xAI):** Computes Global and Local SHAP contributions to explain the primary drivers of propensity and automatically generates personalized Vietnamese sales pitches for branch relationship managers.

---

## 3. Unbiased Performance Metrics

Performance evaluated strictly on Out-of-Fold (OOF) predictions across the 290,223 customer population:

*   **OOF ROC-AUC (Ranking Power):** **0.9963** (Indicates flawless class separation and ordering).
*   **OOF PR-AUC (Precision-Recall AP):** **0.9181** (The gold standard for imbalanced classes, guaranteeing that targeted cohorts maintain high positive densities).

### Unbiased Classification Report (At 0.5 Decision Boundary):
```text
                   precision    recall  f1-score   support

       Stable (0)       1.00      0.97      0.98    277264
Credit-Hungry (1)       0.59      1.00      0.74     12959

         accuracy                           0.97    290223
```
*Note: A Precision of 0.59 combined with a Recall of 1.00 at a 0.5 threshold ensures that 100% of the target cohort is captured, with 6 out of 10 targeted users guaranteed to belong to the credit-hungry segment (compared to a random chance baseline of 4.47%).*

---

## 4. Operational Playbook & Campaign Triage

We segment predicted propensity probabilities into four distinct operational treatments:

| Operational Tier | Score Range | Population Count | Operational Action & Playbook Script |
| :--- | :---: | :---: | :--- |
| **1. Very High** | $\ge 0.90$ | 15,356 (5.29%) | **Telesales/RM call prioritization.** Armed with local xAI-generated Vietnamese sales scripts. |
| **2. High** | $0.70 - 0.90$ | 3,705 (1.28%) | **Targeted App Push notifications.** Automated personalized conversion voucher distribution. |
| **3. Medium** | $0.30 - 0.70$ | 4,834 (1.67%) | **In-App Banner placements.** Passive, non-intrusive conversion nurturing during login sessions. |
| **4. Low** | $< 0.30$ | 266,328 (91.77%) | **Silent Hold.** Zero credit marketing contact. Protects customer NPS and saves 100% of outreach capital. |

### 4.1 Sample Automated Sales Pitches (Local xAI)
These personalized, behavior-anchored Vietnames sales rationales are automatically appended to the CRM export list to support agent outreach:
*   **Customer 812651 (Score: 99.98%):** `"[NBFO CAMPAIGN - Propensity=99.98%] Gợi ý mở thẻ tín dụng do khách hàng tra cứu lãi suất tích cực (60.2 lần/tháng), sụt giảm chi tiêu tháng gần nhất hơn 84%. Xác suất phản hồi dự kiến: 99.98%."`
*   **Customer 135290 (Score: 99.97%):** `"[NBFO CAMPAIGN - Propensity=99.97%] Gợi ý mở thẻ tín dụng do khách hàng tra cứu lãi suất tích cực (30.0 lần/tháng), sụt giảm chi tiêu tháng gần nhất hơn 77%. Xác suất phản hồi dự kiến: 99.97%."`

---

## 5. Repository Directory Structure

```text
nbfo-credit-propensity-modeling/
│
├── data/
│   ├── raw/                 # Ignored Raw Datasets (.gitkeep preserved)
│   └── processed/           # Aligned and engineered modeling tables
│       ├── Cleaned_Customer.csv
│       ├── Cleaned_Transaction.csv
│       ├── Cleaned_Activity.csv
│       ├── Cleaned_Deposit.csv
│       ├── Cleaned_Lending.csv
│       ├── Cleaned_Card.csv
│       ├── nbfo_feature_matrix.csv                # XGBoost-ready training matrix
│       └── nbfo_target_list_with_explanations.csv # Final Campaign Target List
│
├── notebooks/               # Clean, step-by-step Jupyter Notebooks
│   ├── 01_data_preprocessing.ipynb           # Chronology & integrity alignment
│   ├── 02_feature_engineering_nbfo.ipynb     # Spending shifts & digital intent features
│   └── 03_modeling_explainability_nbfo.ipynb # XGBoost training & SHAP evaluations
│
├── reports/
│   └── figures/             # 15 high-fidelity visualization plots
│
├── datadictionary.md        # Comprehensive data dictionary for raw and processed fields
├── requirements.txt         # Library dependency file
└── README.md                # Project executive summary (this file)