# Student Performance Analyzer and Predictor
# Uses pandas for analysis, matplotlib for charts, NumPy (least squares) for prediction.
# NOTE: The data below is SAMPLE data (made up) for demonstration.
# Replace it with your own CSV: df = pd.read_csv("students.csv")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------- 1. Data ----------
data = {
    "name": ["Arun", "Bala", "Charan", "Divya", "Eswar", "Farah",
             "Gokul", "Hari", "Indu", "Jeeva", "Kavin", "Lakshmi"],
    "study_hours": [2, 4, 6, 8, 3, 7, 5, 9, 1, 6, 4, 8],
    "attendance": [60, 75, 85, 95, 70, 90, 80, 98, 50, 88, 72, 92],
    "final_marks": [45, 58, 72, 90, 52, 84, 66, 94, 38, 75, 60, 88],
}
df = pd.DataFrame(data)

# ---------- 2. Analysis ----------
print("===== Basic Statistics =====")
print(df[["study_hours", "attendance", "final_marks"]].describe().round(2))

print("\n===== Correlation with final marks =====")
print(df[["study_hours", "attendance", "final_marks"]].corr()["final_marks"].round(2))

def grade(marks):
    if marks >= 95:
        return "A+"
    elif marks >= 85:
        return "A"
    elif marks >= 75:
        return "B"
    elif marks >= 65:
        return "C"
    return "Needs Improvement"

df["grade"] = df["final_marks"].apply(grade)
print("\n===== Grade Distribution =====")
print(df["grade"].value_counts())

# ---------- 3. Charts ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(df["name"], df["final_marks"], color="steelblue")
axes[0].set_title("Final Marks by Student")
axes[0].set_ylabel("Marks")
axes[0].tick_params(axis="x", rotation=45)

axes[1].scatter(df["study_hours"], df["final_marks"], color="darkorange")
axes[1].set_title("Study Hours vs Final Marks")
axes[1].set_xlabel("Study hours per day")
axes[1].set_ylabel("Final marks")

plt.tight_layout()
plt.savefig("performance_charts.png")
print("\nChart saved as performance_charts.png")

# ---------- 4. Prediction (Linear Regression using NumPy) ----------
# Model: marks = w0 + w1 * study_hours + w2 * attendance
X = np.column_stack([np.ones(len(df)), df["study_hours"], df["attendance"]])
y = df["final_marks"].to_numpy()

weights, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

predicted = X @ weights
ss_res = np.sum((y - predicted) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
print(f"\nModel R^2 score: {1 - ss_res / ss_tot:.2f}")

hours = float(input("\nEnter study hours per day: "))
attend = float(input("Enter attendance percentage: "))
prediction = weights[0] + weights[1] * hours + weights[2] * attend
print(f"Predicted final marks: {prediction:.1f}")
