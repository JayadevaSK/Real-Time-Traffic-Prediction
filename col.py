import pandas as pd

df = pd.read_csv("tomtom_route_data.csv")
print("📋 Column Names in your CSV file:")
print(df.columns)