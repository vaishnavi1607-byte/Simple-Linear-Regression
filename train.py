"""Train and evaluate a Simple Linear Regression model: salary vs. experience."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "Salary_Data.csv"   # columns: YearsExperience, Salary
MODEL_PATH = "salary_model.joblib"

# 1. Load data and separate X (input) and y (output)
df = pd.read_csv(DATA_PATH)
X = df[["YearsExperience"]].values
y = df["Salary"].values

# 2. 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Intercept : {model.intercept_:.2f}")
print(f"Slope     : {model.coef_[0]:.2f}")
print(f"MAE       : {mae:.2f}")
print(f"RMSE      : {rmse:.2f}")
print(f"R2 score  : {r2:.4f}")

# 5. Visualise
plt.scatter(X_train, y_train, color="steelblue", label="Train")
plt.scatter(X_test, y_test, color="orange", label="Test")
plt.plot(X, model.predict(X), color="red", label="Regression line")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary vs Experience")
plt.legend()
plt.savefig("regression_plot.png", dpi=150, bbox_inches="tight")

# 6. Save model and metrics for the Streamlit app
joblib.dump(
    {"model": model, "mae": mae, "rmse": rmse, "r2": r2,
     "min_exp": float(X.min()), "max_exp": float(X.max())},
    MODEL_PATH,
)
print(f"Saved model to {MODEL_PATH}")