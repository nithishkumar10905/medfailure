import os
import io
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, recall_score
)

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS    = os.path.join(os.path.dirname(__file__), "..", "outputs", "models")
REPORTS   = os.path.join(os.path.dirname(__file__), "..", "outputs", "reports")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────────
X = pd.read_csv(os.path.join(PROCESSED, "train_features.csv"))
target = pd.read_csv(os.path.join(PROCESSED, "train_merged.csv"), usecols=["risk_class_clean"])

assert len(X) == len(target), "Row count mismatch between features and target"

y_raw = target["risk_class_clean"]
print(f"[load] X={X.shape}  target distribution:\n{y_raw.value_counts()}\n")

# ── Encode target ──────────────────────────────────────────────────────────────
le = LabelEncoder()
y = le.fit_transform(y_raw)   # alphabetical: I→0, II→1, III→2
classes = le.classes_
print(f"[target] classes={list(classes)}\n")

# ── Train / test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
print(f"[split] train={len(X_train):,}  test={len(X_test):,}\n")

# ── Model definitions ──────────────────────────────────────────────────────────
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, random_state=42, n_jobs=-1
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        objective="multi:softprob", num_class=3,
        max_depth=5, n_estimators=200, learning_rate=0.1,
        random_state=42, n_jobs=-1, eval_metric="mlogloss",
    ),
}

# ── Train, evaluate, collect ───────────────────────────────────────────────────
output_blocks = []
comparison_rows = []

for name, model in models.items():
    print(f"[train] {name} ...")
    model.fit(X_train, y_train, sample_weight=sample_weights)

    y_pred = model.predict(X_test)

    acc        = accuracy_score(y_test, y_pred)
    f1_macro   = f1_score(y_test, y_pred, average="macro")
    f1_weighted= f1_score(y_test, y_pred, average="weighted")
    report     = classification_report(y_test, y_pred, target_names=classes)
    cm         = pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=[f"actual_{c}" for c in classes],
        columns=[f"pred_{c}" for c in classes],
    )
    # class I recall: index 0 in alphabetical encoding
    class_i_recall = recall_score(y_test, y_pred, labels=[0], average="macro")

    comparison_rows.append({
        "model": name,
        "accuracy": round(acc, 4),
        "macro_f1": round(f1_macro, 4),
        "weighted_f1": round(f1_weighted, 4),
        "class_I_recall": round(class_i_recall, 4),
    })

    block = f"""
{'='*60}
Model: {name}
{'='*60}
Accuracy:    {acc:.4f}
Macro F1:    {f1_macro:.4f}
Weighted F1: {f1_weighted:.4f}

--- Classification Report ---
{report}
--- Confusion Matrix ---
{cm.to_string()}
""".strip()

    # XGBoost: append feature importances
    if name == "XGBoost":
        importances = (
            pd.Series(model.feature_importances_, index=X.columns)
            .sort_values(ascending=False)
            .head(20)
        )
        block += f"\n\n--- Top 20 Feature Importances ---\n{importances.to_string()}"

    output_blocks.append(block)
    print(block)
    print()

# ── Comparison table ───────────────────────────────────────────────────────────
comparison = (
    pd.DataFrame(comparison_rows)
    .sort_values("macro_f1", ascending=False)
    .reset_index(drop=True)
)
comparison_str = f"""
{'='*60}
Summary Comparison (sorted by macro_f1 desc)
{'='*60}
{comparison.to_string(index=False)}
""".strip()

print(comparison_str)

# ── Save models ────────────────────────────────────────────────────────────────
joblib.dump(models["LogisticRegression"], os.path.join(MODELS, "logistic_regression.pkl"))
joblib.dump(models["RandomForest"],       os.path.join(MODELS, "random_forest.pkl"))
models["XGBoost"].save_model(            os.path.join(MODELS, "risk_classifier.json"))
print("\n[saved] models → outputs/models/")

# ── Save report ────────────────────────────────────────────────────────────────
full_report = "\n\n".join(output_blocks) + "\n\n" + comparison_str
report_path = os.path.join(REPORTS, "model_evaluation.txt")
with open(report_path, "w") as f:
    f.write(full_report)
print(f"[saved] report → {report_path}")
