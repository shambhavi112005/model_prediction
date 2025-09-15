# main.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Step 1: Load dataset
# -----------------------------
df = pd.read_csv("data.csv.csv")

# Drop unnamed columns (if any exist in dataset)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Encode diagnosis (M=1, B=0)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

print("\nDataset info after cleaning:")
print(df.info())
print("\nTarget distribution:")
print(df['diagnosis'].value_counts())

# -----------------------------
# Step 2: Features and target
# -----------------------------
# -----------------------------
# Step 2: Features and target
# -----------------------------
y = df['diagnosis']
X = df.drop(columns=['diagnosis'])

# Handle missing values in features
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

print("\nAfter handling NaNs:")
print("NaNs in X:", X.isna().sum().sum())
print("NaNs in y:", y.isna().sum())


print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)

# -----------------------------
# Step 3: Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Step 4: Standardization
# -----------------------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# -----------------------------
# Step 5: Logistic Regression
# -----------------------------
lr = LogisticRegression(max_iter=500)
lr.fit(X_train_s, y_train)

# Predictions
y_pred = lr.predict(X_test_s)

# -----------------------------
# Step 6: Evaluation
# -----------------------------
print("\nModel Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# Step 7: Visualization
# -----------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign (0)', 'Malignant (1)'],
            yticklabels=['Benign (0)', 'Malignant (1)'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

import pickle

# -----------------------------
# Step 8: Save trained model and scaler
# -----------------------------

# Save the trained Logistic Regression model
with open('model.pkl', 'wb') as f:
    pickle.dump(lr, f)

# Save the StandardScaler used for preprocessing
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nTrained model and scaler saved as 'model.pkl' and 'scaler.pkl'")
