import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("tomtom_route_data.csv")

#Check for missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Drop rows with missing values
df.dropna(inplace=True)

# Convert 'Timestamp' to datetime
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Extract Hour from Timestamp
df['Hour'] = df['Timestamp'].dt.hour

#Correlation matrix
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# === Plot: Travel Time and Traffic Delay on the same graph by Hour ===
plt.figure(figsize=(10, 6))
hourly_avg = df.groupby('Hour')[['Travel Time (min)', 'Traffic Delay (min)']].mean()

sns.lineplot(data=hourly_avg, marker='o')
plt.title("Average Travel Time and Traffic Delay by Hour", fontsize=14)
plt.xlabel("Hour of Day")
plt.ylabel("Minutes")
plt.grid(True)
plt.legend(title="Metric")
plt.tight_layout()
plt.show()




