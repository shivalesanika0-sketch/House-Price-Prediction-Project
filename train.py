import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# Load dataset
df = pd.read_csv("data.csv")

print("Dataset preview:")
print(df.head())

# Features & Target
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nModel saved successfully!")

# -------- Visualization --------

# 1. Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

# 2. Area vs Price
plt.figure()
sns.regplot(x=df['area'], y=df['price'])
plt.title("Area vs Price")
plt.show()

# -------- Test Custom Input --------
sample = np.array([[2000, 3, 2]])
sample_scaled = scaler.transform(sample)
predicted_price = model.predict(sample_scaled)

print("\nSample Prediction (2000 sqft, 3 bed, 2 bath):")
print("Predicted Price:", int(predicted_price[0]))