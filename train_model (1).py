"""
train_model.py
Trains a RandomForest classifier on the Wisconsin Breast Cancer Diagnostic
dataset (built into scikit-learn — no download needed) and saves:
  - the trained model
  - the feature names
  - a handful of example patient rows (for demo presets)

Run this ONCE before launching the app:
    python train_model.py
"""

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

print("Loading dataset...")
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target  # 0 = malignant, 1 = benign (sklearn's convention)

# Flip so 1 = malignant (higher risk), which is more intuitive for a "risk score"
y_risk = 1 - y

print(f"Dataset shape: {X.shape[0]} samples, {X.shape[1]} features")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_risk, test_size=0.2, random_state=42, stratify=y_risk
)

print("Training RandomForest classifier...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print(f"Test accuracy: {accuracy_score(y_test, preds):.3f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, probs):.3f}")

# Save model
joblib.dump(model, "model.joblib")

# Save feature names (order matters — must match model input order)
joblib.dump(list(X.columns), "feature_names.joblib")

# Save a few example rows for demo presets: 2 low-risk, 2 high-risk
full_df = X.copy()
full_df["risk_label"] = y_risk
low_risk_examples = full_df[full_df.risk_label == 0].sample(2, random_state=1)
high_risk_examples = full_df[full_df.risk_label == 1].sample(2, random_state=1)
examples = pd.concat([low_risk_examples, high_risk_examples])
examples.to_csv("example_patients.csv", index=False)

# Save the full dataset too, for the correlation heatmap in the Data Explorer tab
full_df.to_csv("full_dataset.csv", index=False)

print("\nSaved: model.joblib, feature_names.joblib, example_patients.csv, full_dataset.csv")
print("Now run: streamlit run app.py")
