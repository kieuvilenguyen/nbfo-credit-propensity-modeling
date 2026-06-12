# Data Dictionary - Next Best Financial Offer (NBFO) Pipeline

This document details the database schema of the raw retail banking snapshots and the final engineered features utilized in the predictive machine learning pipeline.

---

## 1. Raw Core Ledger Database Schema

### 1.1 Table: Data_Customer
*Contains general demographic and digital registration profiles of individual retail customers.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Primary Key** |
| `CLIENT_SEX` | Customer gender (M: Male, F: Female) | Text | - |
| `CLIENT_CREATE_DATE` | Date when the physical customer account (CIF) opened | Date | - |
| `DATE_OF_BIRTH` | Date of birth of the customer | Date | - |
| `STAFF` | Internal bank staff indicator (Y: Yes, N: No) | Text | - |
| `IB_REGISTER_DATE` | Date when the customer registered for Digital E-Banking | Date | - |
| `EB_REGISTER_CHANNEL` | Acquisition channel of E-Banking registration (BRANCH, mobile...) | Text | - |
| `SMS` | Registered for SMS notification alerts (Y: Yes, N: No) | Text | - |
| `VERIFY_METHOD` | Primary online transaction authentication method (Smart OTP, SMS...) | Text | - |

### 1.2 Table: Data_Transaction
*Records historical financial transactions executed on digital platforms.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `TRXN_LV1` | High-level transaction group level 1 (Transfer, Payment, Topup) | Text | - |
| `TRXN_LV2` | Detailed transaction group level 2 (Outside_bank, eWallet...) | Text | - |
| `TRANS_DATE` | Date of the financial transaction | Date | - |
| `DAY_OF_WEEK` | Logged day of the week (Mon, Tue, Wed...) | Text | - |
| `TRANS_HOUR` | Hourly window of transaction execution (0h - 23h) | Number | - |
| `TRANS_NO` | Aggregated count of transactions in this hourly window | Number | - |
| `TRANS_AMOUNT` | Aggregated transaction value (VND) in this hourly window | Number | - |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Foreign Key** |

### 1.3 Table: Data_Activity
*Records non-financial digital interactions and touchpoint activities.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `ACTIVITY_DATE` | Date of the digital interaction | Date | - |
| `DAY_OF_WEEK` | Day of the week of interaction (Mon, Tue, Wed...) | Text | - |
| `ACTIVITY_HOUR` | Hourly window of interaction execution (0h - 23h) | Number | - |
| `ACTIVITY_NO` | Sequential activity transaction indicator | Number | - |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Foreign Key** |
| `ACTIVITY_NAME` | Interaction description (LOGIN, MB_INTEREST_RATE_VIEW...) | Text | - |

### 1.4 Table: Data_Deposit
*Monthly balance snapshots of transactional and savings deposits.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `MONTH` | End-of-month reporting checkpoint | Date | - |
| `COUNT_CA_ACCT` | Number of active Current Accounts (CA) owned | Number | - |
| `AVG_CA_BALANCE` | Monthly average balance in Current Accounts (VND) | Number | - |
| `COUNT_TD_ACCT` | Number of active Term Deposit Accounts (TD) owned | Number | - |
| `AVG_TD_BALANCE` | Monthly average balance in Term Deposit Accounts (VND) | Number | - |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Foreign Key** |

### 1.5 Table: Data_Lending
*Monthly snapshots of active outstanding loan liabilities.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `MONTH` | End-of-month reporting checkpoint | Date | - |
| `COUNT_OF_LOAN` | Number of active outstanding loan contracts | Number | - |
| `AVG_LOAN_AMOUNT` | Monthly average outstanding lending balance (VND) | Number | - |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Foreign Key** |

### 1.6 Table: Data_Card
*Monthly snapshots of debit and credit card ownership.*

| Column Name | Description | Data Type | Key Type |
| :--- | :--- | :--- | :--- |
| `MONTH` | End-of-month reporting checkpoint | Date | - |
| `COUNT_CREDITCARD` | Number of active outstanding Credit Cards owned | Number | - |
| `COUNT_DEBITCARD` | Number of active outstanding Debit Cards owned | Number | - |
| `CUSTOMER_NUMBER` | Encoded unique customer identifier | Text | **Foreign Key** |

---

## 2. Model Feature Matrix (`nbfo_feature_matrix.csv`)

### 2.1 Target Label (Model Label)
*   **`credit_hungry`** *(Binary: 0 or 1)*: Target label indicating credit propensity. Set to `1` if a customer demonstrates active interest rate querying (`ir_query_count >= 26`) AND experiences liquidity stress (`topup_count >= 10` or spending slope `relative_slope < -0.15`).

### 2.2 Model Predictors (Non-Leaking Features)
The following features are curated for model training. All direct leakage variables used to formulate the target are excluded:

| Feature Name | Originating Table | Rationale & Description |
| :--- | :--- | :--- |
| `avg_amount` | `Transaction` | Average single transaction value (VND). |
| `total_trans` | `Transaction` | Total transactions executed annually. |
| `unique_days` | `Transaction` | Total active transactional days in the year. |
| `max_single_amount`| `Transaction` | Maximum single transaction value (VND). |
| `burst_ratio` | `Transaction` | Peak daily velocity index (Max daily count / Mean daily count). |
| `max_deviation` | `Transaction` | Peak spending spike ratio relative to personal 3-month baseline. |
| `std_monthly_amount`| `Transaction` | Standard deviation of cash outflow across months. |
| `spend_mom_ratio` | `Transaction` | Month-on-Month spending ratio (Last Month / Previous Month). |
| `total_outflow` | `Transaction` | Total annual cumulative cash outflow (VND). |
| `active_months` | `Deposit` | Number of months active in the ledger. |
| `ir_query_intensity`| `Activity` | Average interest rate queries browsed per active month (Intent proxy). |
| `topup_avg` | `Transaction` | Average mobile/wallet funding transaction size (VND) (Budget constraint proxy). |
| `hf_small_payment` | `Transaction` | Count of small bill utility payments under system median value. |
| `spend_per_login` | `Transaction/Activity` | Cumulated cash outflow standardized per login session. |