import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

# Ignore specific sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Load dataset
df = pd.read_csv('tomtom_route_data.csv')

# Clean and preprocess
print("\n🔍 Missing values before cleaning:")
print(df.isnull().sum())

df.dropna(inplace=True)

# Extract hour from timestamp
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df['Hour'] = df['Timestamp'].dt.hour

# Define features and target
X = df[['Hour', 'Traffic Delay (min)', 'Distance (km)']]
y = df['Travel Time (min)']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Check sample size for GridSearchCV
print(f"\n📦 Total samples: {len(df)}")

cv_folds = 5
if len(df) < 25:
    cv_folds = 2
    print(f"⚠️ Small dataset detected. Reducing cross-validation folds to {cv_folds}")

# Linear Regression and hyperparameter tuning
model = LinearRegression()
param_grid = {
    'fit_intercept': [True, False]
}

grid_search = GridSearchCV(model, param_grid, cv=cv_folds)
grid_search.fit(X_train, y_train)

# Predictions
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

# Metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\n🔎 Model Evaluation:")
print(f"✅ R-squared Score: {r2:.4f}")
print(f"📉 Mean Absolute Error (MAE): {mae:.4f}")
print(f"📊 Mean Squared Error (MSE): {mse:.4f}")

# Show best hyperparameters
print("\nBest Parameters from GridSearchCV:")
print(grid_search.best_params_)

