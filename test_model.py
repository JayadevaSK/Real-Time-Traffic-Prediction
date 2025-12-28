import joblib
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()
# Just saving a dummy model to test saving works
joblib.dump(model, "test_model.pkl")
print("Test model saved.")
