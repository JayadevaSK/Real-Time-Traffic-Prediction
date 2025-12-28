import os
os.environ["PYSPARK_PYTHON"] = "C:/Users/DELL/AppData/Local/Programs/Python/Python310/python.exe"
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml import Pipeline
import pandas as pd

# Initialize Spark session
spark = SparkSession.builder.appName("TrafficPrediction").getOrCreate()

# Load your CSV data
df = spark.read.csv("tomtom_route_data.csv", header=True, inferSchema=True)

# Show the first few rows of the data
df.show(5)

# Prepare the features (excluding 'Timestamp' as it's not numeric)
feature_cols = ['Traffic Delay (min)', 'Distance (km)']  # These are your input features
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Apply the assembler transformation to add the 'features' column
df = assembler.transform(df)

# Define the label column (target variable)
df = df.select("features", "Travel Time (min)")  # Use "Travel Time (min)" as the label (target variable)

# Split the data into training and test sets (80% train, 20% test)
train_data, test_data = df.randomSplit([0.8, 0.2])

# Initialize the Linear Regression model
lr = LinearRegression(featuresCol="features", labelCol="Travel Time (min)")

# Create the pipeline
pipeline = Pipeline(stages=[lr])

# Fit the model on the training data
model = pipeline.fit(train_data)

# Evaluate the model on the test data
test_results = model.transform(test_data)
test_results.show(5)

# Calculate the Root Mean Squared Error (RMSE)
from pyspark.ml.evaluation import RegressionEvaluator
evaluator = RegressionEvaluator(labelCol="Travel Time (min)", predictionCol="prediction", metricName="rmse")
rmse = evaluator.evaluate(test_results)
print(f"Root Mean Squared Error (RMSE): {rmse}")

# Plot the predictions vs actual data (optional)
import matplotlib.pyplot as plt
y_true = test_results.select("Travel Time (min)").rdd.flatMap(lambda x: x).collect()
y_pred = test_results.select("prediction").rdd.flatMap(lambda x: x).collect()

plt.figure(figsize=(10, 5))
plt.plot(y_true, label="Actual Travel Time")
plt.plot(y_pred, label="Predicted Travel Time")
plt.legend()
plt.xlabel("Sample")
plt.ylabel("Travel Time (min)")
plt.title("Actual vs Predicted Travel Time")
plt.grid(True)
plt.tight_layout()
plt.show()
# Save the trained pipeline model
model.save("model")

# Stop the Spark session
spark.stop()
