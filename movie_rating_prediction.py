
# Movie Rating Prediction with Python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset (Replace with actual path or use pd.read_csv for a real CSV)
df = pd.read_csv('movie_dataset.csv')

# Basic data cleaning
df.dropna(inplace=True)
df['genre'] = df['genre'].astype('category').cat.codes
df['director'] = df['director'].astype('category').cat.codes

# Feature selection
X = df[['budget', 'genre', 'director']]
y = df['rating']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
lr = LinearRegression()
rf = RandomForestRegressor()

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Predict and evaluate
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

print("Linear Regression R2 Score:", r2_score(y_test, y_pred_lr))
print("Random Forest R2 Score:", r2_score(y_test, y_pred_rf))

# Visualization
plt.scatter(y_test, y_pred_rf)
plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")
plt.title("Random Forest Predictions vs Actual Ratings")
plt.show()
