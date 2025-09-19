import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("crocodile_dataset.csv")

# ---------------------------
# Linear Regression
# ---------------------------
X_lin = df[["Observed Length (m)"]].values
y_lin = df["Observed Weight (kg)"].values

lin_reg = LinearRegression()
lin_reg.fit(X_lin, y_lin)

# Equation
print("Linear Regression Equation:")
print(f"Weight = {lin_reg.intercept_:.2f} + {lin_reg.coef_[0]:.2f} * Length")

# Predictions for plotting
x_range = np.linspace(X_lin.min(), X_lin.max(), 100).reshape(-1, 1)
y_pred = lin_reg.predict(x_range)

# Plot Linear Regression
plt.figure(figsize=(8,5))
sns.scatterplot(x="Observed Length (m)", y="Observed Weight (kg)", data=df, alpha=0.6, label="Data")
plt.plot(x_range, y_pred, color="red", linewidth=2, label="Regression Line")
plt.title("Linear Regression: Length vs Weight")
plt.xlabel("Observed Length (m)")
plt.ylabel("Observed Weight (kg)")
plt.legend()
plt.show()

# ---------------------------
# Logistic Regression
# ---------------------------
# Filter to only Adults & Juveniles
df_filtered = df[df["Age Class"].isin(["Adult", "Juvenile"])].copy()
df_filtered["Age_Class_Binary"] = df_filtered["Age Class"].map({"Juvenile":0, "Adult":1})

X_log = df_filtered[["Observed Length (m)", "Observed Weight (kg)"]].values
y_log = df_filtered["Age_Class_Binary"].values

X_train, X_test, y_train, y_test = train_test_split(X_log, y_log, test_size=0.2, random_state=42)

log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)
y_pred_log = log_reg.predict(X_test)

acc = accuracy_score(y_test, y_pred_log)

# Equation (coefficients)
print("\nLogistic Regression Equation:")
print(f"logit(p) = {log_reg.intercept_[0]:.2f} + "
      f"{log_reg.coef_[0][0]:.2f}*Length + {log_reg.coef_[0][1]:.2f}*Weight")
print(f"Classification Accuracy: {acc:.2f}")

# Plot Logistic Regression (probability vs Length, keeping Weight fixed at mean)
plt.figure(figsize=(8,5))
sns.scatterplot(x="Observed Length (m)", y="Age_Class_Binary", data=df_filtered, alpha=0.6, label="Data")
x_vals = np.linspace(X_log[:,0].min(), X_log[:,0].max(), 100)
y_prob = log_reg.predict_proba(np.c_[x_vals, np.full_like(x_vals, X_log[:,1].mean())])[:,1]
plt.plot(x_vals, y_prob, color="red", linewidth=2, label="Logistic Regression Probability (Adult)")
plt.title(f"Logistic Regression: Probability of Adult (Accuracy={acc:.2f})")
plt.xlabel("Observed Length (m)")
plt.ylabel("Probability of being Adult")
plt.legend()
plt.show()
