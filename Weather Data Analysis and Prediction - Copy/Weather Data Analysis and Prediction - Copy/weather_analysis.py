import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. LOAD AND CLEAN DATA
# ==========================================
print("--- Loading Data ---")
# Load the dataset
df = pd.read_csv('weather_data.csv')

# Convert Date column to datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Check for missing values
print("Missing values per column:\n", df.isnull().sum())
print("\nDataset Preview:")
print(df.head())

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (VISUALIZATION)
# ==========================================
print("\n--- Generating Trend Plot ---")
plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['MaxTemp'], marker='o', color='orange', label='Max Temp')
plt.title('Max Temperature Over Time')
plt.xlabel('Date')
plt.ylabel('Temperature (°C)')
plt.grid(True)
plt.legend()
# Note: This will pause the script until you close the graph window
plt.show() 

# ==========================================
# 3. FEATURE ENGINEERING (LAG FEATURES)
# ==========================================
print("\n--- Engineering Features ---")
# Create a feature for yesterday's max temperature
df['Yesterday_MaxTemp'] = df['MaxTemp'].shift(1)

# Drop rows with NaN values created by the shift
df = df.dropna()

print("Data with Lag Feature preview:")
print(df[['Date', 'Yesterday_MaxTemp', 'MaxTemp']].head())

# ==========================================
# 4. MODEL TRAINING AND EVALUATION
# ==========================================
print("\n--- Training Prediction Model ---")
# Define Features (X) and Target (y)
X = df[['Yesterday_MaxTemp', 'Humidity', 'WindSpeed']]
y = df['MaxTemp']

# Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions using the test data
y_pred = model.predict(X_test)

# Evaluate model performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===============================")
print("       MODEL EVALUATION        ")
print("===============================")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared Score (R2):    {r2:.2f}")
print("===============================")