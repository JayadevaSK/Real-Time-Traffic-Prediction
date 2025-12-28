from sklearn.metrics import r2_score

# After training the model (assuming y_test and y_pred are defined):
r2 = r2_score(y_test, y_pred)
print(f"R-squared: {r2}")
