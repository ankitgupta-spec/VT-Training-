# CreditShield AI — GenAI-Powered Credit Delinquency Risk Engine

**Practical Training / Internship Mini-Project (CS110595)**  
**Student:** Ankit Gupta | **Branch:** B.Tech CSE (AI & ML) | **Roll No:** 242505069012 | **Enrollment:** SSPU20251566  
**Training Program:** Tata GenAI-Powered Data Analytics Job Simulation (Forage) — Completed December 15, 2026  

---

## Problem Statement
Financial institutions lose significant revenue when delinquent credit accounts are identified only after 60–90 days of missed payments. Meanwhile, black-box AI models fail regulatory explainability standards and can introduce geographic proxy bias.

**CreditShield AI** addresses this real-world problem by combining:
1. **Outlier-Robust Data Cleaning:** Group-wise median imputation for missing `Income` and `Loan_Balance` values.
2. **Interpretable Risk Modeling:** Class-weighted Logistic Regression tuned to prioritize **Recall** (catching at-risk borrowers early).
3. **Plain-Language Explainability:** Local feature contribution breakdown showing *why* an account was flagged.
4. **Agentic Collections Routing:** Automates low/medium-risk reminders while escalating high-risk hardship cases to **Human-in-the-Loop** specialists.
5. **Fairness & Proxy-Bias Guardrail:** Excludes `Location` from training features and audits flag parity across regions.

---

## Verified Model Performance (`n = 500` Accounts)

| Metric | Value | Why It Matters |
| :--- | :---: | :--- |
| **Recall (Sensitivity)** | **90.2%** | Minimizes missed delinquent accounts (False Negatives) |
| **ROC-AUC Score** | **0.93** | Strong separation between delinquent and healthy accounts |
| **Precision** | **74.2%** | Balances outreach cost vs. risk capture |
| **F1-Score** | **0.81** | Overall balanced predictive accuracy |

![CreditShield AI Dashboard Preview](assets/dashboard_preview.png)

---

## Repository Structure
```text
CreditShield-AI/
├── app.py                      # Interactive Streamlit dashboard (Simulator, Watchlist, Fairness Audit)
├── train_model.py              # Data cleaning, model training, explainability & fairness pipeline
├── data/
│   └── geldium_credit_data.csv # 500-account synthetic credit dataset (Geldium Finance schema)
├── assets/
│   └── dashboard_preview.png   # Pre-generated portfolio & fairness summary visual
└── requirements.txt            # Python dependencies
```

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run CLI evaluation & fairness audit
python train_model.py

# 3. Launch the interactive web dashboard
streamlit run app.py
```

---

## Responsible AI Guardrails
- **Transparency:** Every risk score is paired with top plain-English risk drivers instead of opaque neural network weights.
- **Anti-Redlining:** Geographic location is excluded from training and monitored via post-hoc parity ratios.
- **Human-in-the-Loop:** Accounts above 70% delinquency risk are never escalated legally by automation—they route to a human advisor.
