
#%%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
import os
# Load data
train_data = pd.read_csv('train_Data.csv')
test_data = pd.read_csv('test_Data.csv')

# Display  dataset 
print("== TRAIN DATA INFO ==")
print(train_data.info())
print("\n== TEST DATA INFO ==")
print(test_data.info())

# Convert categorical variables to numerical
# Gender mapping
train_data['gender'] = train_data['gender'].map({'Male': 0, 'Female': 1, 'Other': 2})
test_data['gender'] = test_data['gender'].map({'Male': 0, 'Female': 1, 'Other': 2})

# Smoking history mapping
smoking_map = {'never': 0, 'former': 1, 'current': 2, 'other': 3}
train_data['smoking_history'] = train_data['smoking_history'].map(smoking_map)
test_data['smoking_history'] = test_data['smoking_history'].map(smoking_map)

# Fill missing values with mean
train_data.fillna(train_data.mean(), inplace=True)
test_data.fillna(test_data.mean(), inplace=True)

# Separate features and target
X_train = train_data.drop('diabetes', axis=1)
y_train = train_data['diabetes']
X_test = test_data.drop('diabetes', axis=1)
y_test = test_data['diabetes']
# %%

# Train Logistic Regression 
model = LogisticRegression(max_iter=1500)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate F1 
f1 = f1_score(y_test, y_pred)
print(f"\nF1 Score: {f1:.4f}")

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Create visualizations
plt.figure(figsize=(10, 4))

# Plot 1: Correlation heatmap
plt.subplot(1, 2, 1)
correlation = train_data.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Feature Correlation')

# Plot 2: Confusion matrix
plt.subplot(1, 2, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.tight_layout()
plt.show()

print("\nLogistic Regression training completed successfully!")
