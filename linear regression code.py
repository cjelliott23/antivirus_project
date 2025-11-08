# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 20:53:13 2025

@author: cjell
"""
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

antivirus_score = pd.read_csv('antivirus_score.csv')

# Define input and output features
X = antivirus_score[['AVG_Score']]
y = antivirus_score['Cost_Per_Year']


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
model_coefficients = model.coef_
model_intercept = model.intercept_

print(f'mse: {mse}')
print(f'model_coefficients: {model_coefficients}')
print(f'model_intercept: {model_intercept}')

