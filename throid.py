import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    confusion_matrix
)
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

# --- Load Data ---
data = pd.read_csv("D:\\intershipprojectdataset\\thyroid.csv")
print(data.head())

# --- Encode categorical columns first (important for correlation) ---
categorical_cols = data.select_dtypes(include="object").columns.tolist()
print("Categorical columns:", categorical_cols)

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# --- Seaborn Countplot: Target Class Distribution ---
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="Recurred")
plt.title("Class Distribution of Target (Recurred)")
plt.xlabel("Recurred (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --- Seaborn Correlation Heatmap ---
plt.figure(figsize=(12, 8))
sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap of Encoded Features")
plt.tight_layout()
plt.show()

# --- Split data ---
X = data.drop(["Recurred"], axis=1)
y = data["Recurred"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

# --- Train Random Forest ---
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# --- Train Decision Tree ---
dt = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# --- Confusion Matrix Heatmaps ---
rf_cm = confusion_matrix(y_test, rf_pred)
dt_cm = confusion_matrix(y_test, dt_pred)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Greens", xticklabels=[0, 1], yticklabels=[0, 1])
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.subplot(1, 2, 2)
sns.heatmap(dt_cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1])
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

# --- Performance Metrics ---
print("Accuracy (Random Forest):", accuracy_score(y_test, rf_pred))
print("Accuracy (Decision Tree):", accuracy_score(y_test, dt_pred))

print("Precision (Random Forest):", precision_score(y_test, rf_pred, average="weighted"))
print("Precision (Decision Tree):", precision_score(y_test, dt_pred, average="weighted"))

print("Recall (Random Forest):", recall_score(y_test, rf_pred, average="weighted"))
print("Recall (Decision Tree):", recall_score(y_test, dt_pred, average="weighted"))

# --- Save the Decision Tree model ---
with open("decision_classification.pkl", "wb") as file:
    pickle.dump(dt, file)

print("Model saved successfully.")
