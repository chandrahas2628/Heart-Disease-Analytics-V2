import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# -------------------------------------------------------
# Project Paths
# -------------------------------------------------------

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATA_PATH = resource_path("data", "heart_cleaned.csv")
MODEL_PATH = resource_path("models", "chd_model.pkl")
MODEL_PATH = os.path.join(MODEL_DIR, "chd_model.pkl")

# -------------------------------------------------------
# Load Dataset
# -------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("Heart Disease Analytics Model Training")
print("=" * 60)

print(f"\nDataset Shape : {df.shape}")

# -------------------------------------------------------
# Features and Target
# -------------------------------------------------------

target_column = "TenYearCHD"

X = df.drop(columns=[target_column])
y = df[target_column]

# -------------------------------------------------------
# Train Test Split
# -------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# -------------------------------------------------------
# Models
# -------------------------------------------------------

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    )
}

best_model = None
best_accuracy = 0

print("\n")
print("=" * 60)
print("Model Performance")
print("=" * 60)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    print(f"\n{name}")

    print("-" * 40)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# -------------------------------------------------------
# Save Model
# -------------------------------------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("\n")
print("=" * 60)
print("Training Completed Successfully")
print("=" * 60)

print(f"\nBest Accuracy : {best_accuracy:.4f}")

print(f"\nModel Saved To:\n{MODEL_PATH}")