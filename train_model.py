import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib
from math import sqrt
# Load your data
df = pd.read_csv("bangalore_traffic_realistic.csv", parse_dates=["Timestamp"])

# Drop rows with missing values
df = df.dropna(subset=["Distance (km)", "Traffic Delay (min)", "Travel Time (min)"])

# Extract time features
df["hour"] = df["Timestamp"].dt.hour
df["weekday"] = df["Timestamp"].dt.weekday

# Define features and target
X = df[["Distance (km)", "Traffic Delay (min)", "hour", "weekday"]]
y = df["Travel Time (min)"]

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
rmse = sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse:.2f} min")

# Save model
joblib.dump(model, "random_forest_traffic_prediction.pkl")
print("Model saved as random_forest_traffic_prediction.pkl")
