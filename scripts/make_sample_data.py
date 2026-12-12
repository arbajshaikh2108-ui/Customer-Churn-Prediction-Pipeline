"""Generate a synthetic dataset with the same schema as the IBM Telco Churn CSV.

Only for smoke-testing when the real dataset is not available.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 4000
yn = lambda p: rng.choice(["Yes", "No"], n, p=[p, 1 - p])

internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.2])
phone = yn(0.9)


def addon(p):
    return np.where(internet == "No", "No internet service", yn(p))


df = pd.DataFrame({
    "customerID": [f"C{i:05d}" for i in range(n)],
    "gender": rng.choice(["Male", "Female"], n),
    "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
    "Partner": yn(0.48), "Dependents": yn(0.3),
    "tenure": rng.integers(0, 73, n),
    "PhoneService": phone,
    "MultipleLines": np.where(phone == "No", "No phone service", yn(0.4)),
    "InternetService": internet,
    "OnlineSecurity": addon(0.3), "OnlineBackup": addon(0.35),
    "DeviceProtection": addon(0.35), "TechSupport": addon(0.3),
    "StreamingTV": addon(0.4), "StreamingMovies": addon(0.4),
    "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]),
    "PaperlessBilling": yn(0.6),
    "PaymentMethod": rng.choice(["Electronic check", "Mailed check",
                                 "Bank transfer (automatic)", "Credit card (automatic)"], n),
})
base = np.where(internet == "Fiber optic", 70, np.where(internet == "DSL", 50, 20))
df["MonthlyCharges"] = (base + rng.normal(0, 8, n) + 5 * (df["StreamingTV"] == "Yes")).round(2)
df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"]).round(2).astype(str)
df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # same quirk as the real dataset

logit = (-1.0 + 1.3 * (df["Contract"] == "Month-to-month") - 0.04 * df["tenure"]
         + 0.8 * (internet == "Fiber optic") + 0.6 * (df["PaymentMethod"] == "Electronic check")
         - 0.5 * (df["TechSupport"] == "Yes") + 0.01 * (df["MonthlyCharges"] - 60))
df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
df.to_csv("data/sample_churn.csv", index=False)
print("Wrote data/sample_churn.csv", df["Churn"].value_counts(normalize=True).round(3).to_dict())
