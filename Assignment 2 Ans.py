import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. LOAD DATA
# The dataset contains features crucial for understanding load types [cite: 5]
df = pd.read_csv('load_data.csv')

# 2. DATA PREPROCESSING
# Convert Date_Time to datetime to implement the validation strategy [cite: 9]
df['Date_Time'] = pd.to_datetime(df['Date_Time'], dayfirst=True)
df = df.sort_values('Date_Time')

# Handle missing values to ensure data quality [cite: 3]
df = df.fillna(method='ffill').fillna(method='bfill')

# 3. FEATURE ENGINEERING
# NSM is Number of Seconds from Midnight [cite: 7]
# We derive extra features to help the model learn temporal patterns
df['Hour'] = df['Date_Time'].dt.hour
df['DayOfWeek'] = df['Date_Time'].dt.dayofweek

# 4. VALIDATION STRATEGY: LAST MONTH AS TEST SET
# Using the last month of data assesses the model's ability to generalize to recent data [cite: 9, 10]
last_month_start = df['Date_Time'].max() - pd.DateOffset(months=1)
train_df = df[df['Date_Time'] < last_month_start]
test_df = df[df['Date_Time'] >= last_month_start]

# 5. EXPLORATORY DATA ANALYSIS (EDA)
print("--- Dataset Information ---")
print(df.info())

# Visualizing feature importance/correlation (EDA Requirement) [cite: 3]
plt.figure(figsize=(10, 8))
sns.heatmap(df.drop(['Date_Time', 'Load_Type'], axis=1).corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Map')
plt.show()

# 6. MODEL SELECTION & TRAINING
# Features identified in data description [cite: 7]
features = ['Usage_kWh', 'Lagging_Current_Reactive.Power_kVarh', 
            'Leading_Current_Reactive_Power_kVarh', 'CO2(tCO2)', 
            'NSM', 'Hour', 'DayOfWeek']

X_train = train_df[features]
y_train = train_df['Load_Type']
X_test = test_df[features]
y_test = test_df['Load_Type']

# Initialize the Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. EVALUATION
# Metrics specific to classification: accuracy, precision, recall, and F1-score 
y_pred = model.predict(X_test)

print("\n--- Model Evaluation Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix Visualization

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Load Type Prediction Confusion Matrix')
plt.show()

print("\n--- Script Finished ---")