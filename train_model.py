"""
CreditShield AI - Credit Delinquency Risk Engine & Fairness Auditor
Developed as part of Tata GenAI-Powered Data Analytics Practical Training (CS110595)
Author: Ankit Gupta (B.Tech CSE - AI & ML, SSTC / SSPU Bhilai)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix

FEATURES = [
    "Age",
    "Income",
    "Credit_Score",
    "Credit_Utilization",
    "Missed_Payments",
    "Loan_Balance",
    "Debt_to_Income_Ratio",
    "Account_Tenure",
]

FEATURE_LABELS = {
    "Credit_Utilization": "High credit utilization ratio",
    "Missed_Payments": "Recent missed payment count",
    "Debt_to_Income_Ratio": "Elevated debt-to-income (DTI) ratio",
    "Credit_Score": "Lower credit score baseline",
    "Loan_Balance": "High outstanding loan balance",
    "Income": "Income-to-obligation gap",
    "Account_Tenure": "Shorter account tenure",
    "Age": "Customer age profile",
}


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load dataset and apply group-wise median imputation to preserve robustness against outliers."""
    df = pd.read_csv(csv_path)
    df["Income"] = df.groupby("Employment_Status")["Income"].transform(
        lambda s: s.fillna(s.median())
    )
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Loan_Balance"] = df.groupby("Credit_Card_Type")["Loan_Balance"].transform(
        lambda s: s.fillna(s.median())
    )
    df["Loan_Balance"] = df["Loan_Balance"].fillna(df["Loan_Balance"].median())
    return df


def train_delinquency_model(df: pd.DataFrame):
    """Train an interpretable, class-weighted Logistic Regression model prioritizing Recall."""
    X = df[FEATURES]
    y = df["Delinquent_Account"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Location & protected attributes are intentionally excluded to prevent proxy discrimination
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "delinquency_rate": round(float(y.mean()), 4),
    }
    return model, scaler, metrics


def classify_tier_and_action(prob: float):
    """Map delinquency probability to risk tier and Agentic AI vs. Human-in-the-Loop action."""
    if prob >= 0.70:
        return (
            "High Risk",
            "Human-in-the-Loop Escalation",
            "Assign to collections specialist for empathetic hardship review & tailored restructuring plan.",
        )
    elif prob >= 0.35:
        return (
            "Medium Risk",
            "Autonomous AI (Guardrailed)",
            "Send personalized digital payment reminder with self-service flexible installment options.",
        )
    else:
        return (
            "Low Risk",
            "Autonomous AI (Routine)",
            "Standard automated pre-due SMS/email nudge; no manual intervention required.",
        )


def explain_prediction(row_df: pd.DataFrame, model, scaler) -> list:
    """Compute local linear feature contributions (model-grounded) and translate to plain English."""
    scaled_vals = scaler.transform(row_df[FEATURES])[0]
    contribs = scaled_vals * model.coef_[0]
    paired = sorted(zip(FEATURES, contribs), key=lambda x: x[1], reverse=True)

    reasons = []
    for feat, score in paired[:3]:
        if score > 0:
            reasons.append(f"{FEATURE_LABELS[feat]} (+{score:.2f} risk impact)")
        else:
            reasons.append(f"{FEATURE_LABELS[feat]} acts as a protective factor ({score:.2f})")
    return reasons


def run_fairness_audit(df: pd.DataFrame, model, scaler, group_col: str = "Location") -> pd.DataFrame:
    """Evaluate Disparate Impact (selection rate ratio across geographic/demographic groups)."""
    X_scaled = scaler.transform(df[FEATURES])
    df_eval = df.copy()
    df_eval["Risk_Prob"] = model.predict_proba(X_scaled)[:, 1]
    df_eval["Flagged_High_Risk"] = (df_eval["Risk_Prob"] >= 0.70).astype(int)

    summary = (
        df_eval.groupby(group_col)
        .agg(
            Accounts=("Customer_ID", "count"),
            Avg_Risk_Prob=("Risk_Prob", "mean"),
            High_Risk_Flag_Rate=("Flagged_High_Risk", "mean"),
        )
        .reset_index()
    )
    max_rate = summary["High_Risk_Flag_Rate"].max()
    summary["Parity_Ratio"] = np.where(
        max_rate > 0, (summary["High_Risk_Flag_Rate"] / max_rate).round(2), 1.0
    )
    return summary


if __name__ == "__main__":
    data_file = os.path.join(os.path.dirname(__file__), "data", "geldium_credit_data.csv")
    df = load_and_clean_data(data_file)
    model, scaler, metrics = train_delinquency_model(df)
    audit = run_fairness_audit(df, model, scaler, "Location")

    print("=== CreditShield AI Model Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("\n=== Geographic Proxy-Bias Fairness Audit ===")
    print(audit.to_string(index=False))
