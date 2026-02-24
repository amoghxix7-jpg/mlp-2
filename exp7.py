import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
file_path = "life_expectancy_data.csv"  # Update with the actual file path
df = pd.read_csv(file_path)

# Display basic dataset information
print(df.info())
print(df.describe())

# Handling missing values
df.fillna(df.mean(), inplace=True)

# Selecting relevant features and target variable
target = 'Life expectancy '
features = ['Adult Mortality', 'infant deaths', 'Alcohol', 'percentage expenditure', 'Hepatitis B',
            'Measles ', 'BMI', 'under-five deaths ', 'Polio', 'Total expenditure', 'Diphtheria ',
            'HIV/AIDS', 'GDP', 'Population', 'thinness  1-19 years', 'thinness 5-9 years',
            'Income composition of resources', 'Schooling']

X = df[features]
y = df[target]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a regression model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error: {mse}')
print(f'R-squared Score: {r2}')

# Feature Importance Analysis
feature_importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("Top 5 Predictors of Life Expectancy:")
print(feature_importance.head())

# Visualizing Feature Importance
plt.figure(figsize=(12,6))
sns.barplot(x=feature_importance, y=feature_importance.index)
plt.title('Feature Importance in Predicting Life Expectancy')
plt.show()

# Correlation Analysis
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

# 1. Do predicting factors affect life expectancy?
predictor_effect = feature_importance.head(10)
print("Most significant predictors of Life Expectancy:")
print(predictor_effect)

# 2. Should a country with lower life expectancy increase healthcare expenditure?
healthcare_effect = df[['Life expectancy ', 'percentage expenditure']].corr().iloc[0, 1]
print(f'Correlation between Life Expectancy and Healthcare Expenditure: {healthcare_effect}')

# 3. How do Infant and Adult mortality rates affect life expectancy?
mortality_effect = df[['Life expectancy ', 'Adult Mortality', 'infant deaths']].corr()
print(mortality_effect)

# 4. Correlation with eating habits, lifestyle, smoking, drinking, etc.
lifestyle_factors = df[['Life expectancy ', 'Alcohol', 'BMI', 'HIV/AIDS', 'thinness  1-19 years']].corr()
print(lifestyle_factors)

# 5. Impact of schooling on lifespan
schooling_effect = df[['Life expectancy ', 'Schooling']].corr().iloc[0, 1]
print(f'Correlation between Life Expectancy and Schooling: {schooling_effect}')

# 6. Relationship with drinking alcohol
alcohol_effect = df[['Life expectancy ', 'Alcohol']].corr().iloc[0, 1]
print(f'Correlation between Life Expectancy and Alcohol Consumption: {alcohol_effect}')

# 7. Do densely populated countries have lower life expectancy?
density_effect = df[['Life expectancy ', 'Population']].corr().iloc[0, 1]
print(f'Correlation between Life Expectancy and Population Density: {density_effect}')

# 8. Impact of Immunization coverage on Life Expectancy
immunization_effect = df[['Life expectancy ', 'Polio', 'Diphtheria ', 'Hepatitis B']].corr()
print(immunization_effect)
