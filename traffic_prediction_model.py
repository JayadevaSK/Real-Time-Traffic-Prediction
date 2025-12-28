import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load the dataset
df = pd.read_csv("tomtom_route_data.csv")

# Check for missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Drop rows with missing values (if any)
df.dropna(inplace=True)

# Convert 'Timestamp' to datetime
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Extract time-related features
df['Hour'] = df['Timestamp'].dt.hour
df['Day'] = df['Timestamp'].dt.day_name()

# Show correlation
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# Model Training: Predict 'Travel Time (min)' based on 'Hour' and 'Traffic Delay (min)'
X = df[['Hour', 'Traffic Delay (min)']]
y = df['Travel Time (min)']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): {mae}")
print(f"Mean Squared Error (MSE): {mse}")

# Create the plot with twin axes
fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot Travel Time (min) on the left y-axis
sns.lineplot(x='Hour', y='Travel Time (min)', data=df, estimator='mean', label='Travel Time (min)', color='blue', ax=ax1)
ax1.set_xlabel('Hour')
ax1.set_ylabel('Travel Time (min)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

# Create the second y-axis for Traffic Delay (min)
ax2 = ax1.twinx()
sns.lineplot(x='Hour', y='Traffic Delay (min)', data=df, estimator='mean', label='Traffic Delay (min)', color='red', ax=ax2)
ax2.set_ylabel('Traffic Delay (min)', color='red')
ax2.tick_params(axis='y', labelcolor='red')

# Add title and grid
plt.title('Average Travel Time and Traffic Delay by Hour of Day')
ax1.grid(True)

# Show the plot
plt.tight_layout()
plt.show()
