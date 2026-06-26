# Telco Customer Segmentation and Churn Prediction

This project analyzes a telecom company's customer data to predict churn and segment customers into meaningful groups using machine learning.

---

## Overview

Customer churn is one of the most critical challenges in the telecom industry. This project combines churn prediction (supervised learning) with customer segmentation (unsupervised learning) to help identify at-risk customers and group them by behavior and value.

---

## Dataset

**File** `Telco_customer_churn.xlsx`

Key columns used in this project:

| Column | Description |
|---|---|
| Tenure Months | How long the customer has been with the company |
| Monthly Charges | Monthly billing amount |
| Total Charges | Total amount billed |
| Contract | Contract type (Month-to-month, One year, Two year) |
| Internet Service | Type of internet service |
| Payment Method | How the customer pays |
| Tech Support | Whether customer has tech support |
| Churn Label | Whether the customer churned (Yes/No) |
| Churn Value | Binary churn flag (1 = churned) |
| Churn Score | Propensity score |
| CLTV | Customer lifetime value |

---

## Project Workflow

### 1. Exploratory Data Analysis

- Distribution of tenure months and monthly charges
- Churn rate by contract type, internet service, payment method, and tech support
- Correlation matrix across numerical features
- Cross-tabulation of contract type vs churn label

### 2. Data Cleaning

- Converted `Total Charges` to numeric (was stored as string in raw data)
- Filled missing `Total Charges` values (customers with 0 tenure months) with 0
- Dropped identifier and leakage columns before modeling

Dropped columns: `CustomerID`, `Count`, `Country`, `State`, `Zip Code`, `Lat Long`, `Latitude`, `Longitude`, `Churn Label`, `Churn Score`, `CLTV`, `Churn Reason`, `City`

### 3. Feature Engineering

- One-hot encoded all categorical columns using `pd.get_dummies` with `drop_first=True`

### 4. Churn Prediction

**Model** Random Forest Classifier

Train/test split of 80/20 with `random_state=42`.

Approaches explored:

**Baseline** Standard Random Forest (100 trees)

**Approach 1** Class-balanced Random Forest using `class_weight='balanced'` to handle churn class imbalance

**Approach 2** Hyperparameter tuning with 300 trees and max depth of 10

**Approach 3** Feature importance analysis; low-importance features (`Phone Service_Yes`, `Multiple Lines_No phone service`) removed

**Approach 4** Grid search over combinations of tree count (100 to 500) and depth (5 to 20), ranked by recall and accuracy

**Model Results**

Baseline model (100 trees, no class balancing):

| Metric | Score |
|---|---|
| Accuracy | 0.7975 |
| Precision | 0.6429 |
| Recall | 0.5146 |
| F1 Score | 0.5714 |

Final tuned model (300 trees, max depth 10, class weight balanced):

| Metric | Score |
|---|---|
| Accuracy | 0.7903 |
| Precision | 0.5823 |
| Recall | 0.7913 |
| F1 Score | 0.6712 |
| ROC AUC | 0.8601 |

5-fold Cross Validation on the final model:

| Metric | Mean Score |
|---|---|
| CV Accuracy | 0.7941 |
| CV Recall | 0.7784 |

> Recall was prioritized over precision because catching churners early (even with some false positives) is more valuable to a retention campaign than missing real churners.

### 5. Customer Segmentation

After training the final model (`300 trees`, `max_depth=10`, `class_weight='balanced'`), churn probabilities were generated for all customers.

A segmentation dataset was built with these features:

- Tenure Months
- Monthly Charges
- Total Charges
- Churn Probability

**KMeans Clustering**

The elbow method was used to determine the optimal number of clusters. Final model used **K = 3**.

Resulting customer segments:

| Cluster | Label |
|---|---|
| 0 | Budget Loyal Customers |
| 1 | High Risk New Customers |
| 2 | Loyal Premium Customers |

Segment relationships were visualized across:
- Tenure vs Monthly Charges
- Tenure vs Churn Probability
- Monthly Charges vs Churn Probability
- Total Charges vs Churn Probability

---

## Tech Stack

- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn (RandomForestClassifier, KMeans, StandardScaler, metrics)

---

## File Structure

```
.
├── customer_segmentation_and_churn_value_project.ipynb   # Main notebook
├── Telco_customer_churn.xlsx                             # Dataset
└── README.md                                             # Project documentation
```

---

## How to Run

1. Clone this repository
2. Place `Telco_customer_churn.xlsx` in the same directory as the notebook
3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

4. Open and run the notebook

```bash
jupyter notebook customer_segmentation_and_churn_value_project.ipynb
```

---

## Key Insights

- Customers on month-to-month contracts churn at a significantly higher rate than those on annual or two-year contracts
- New customers with high monthly charges represent the highest-risk segment
- Longer-tenured customers with lower charges form a stable, loyal base
- The optimal Random Forest configuration achieved strong recall on churned customers, which is the priority metric in retention campaigns

---

## Author

Tanisha Gaur
