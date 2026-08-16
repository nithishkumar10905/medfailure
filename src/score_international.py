import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS    = os.path.join(os.path.dirname(__file__), "..", "outputs", "models")

# ── 1. Load model ──────────────────────────────────────────────────────────────
model = XGBClassifier()
model.load_model(os.path.join(MODELS, "risk_classifier.json"))
print("[load] model loaded from risk_classifier.json")

# ── 2. Load score features ─────────────────────────────────────────────────────
score_features = pd.read_csv(os.path.join(PROCESSED, "score_features.csv"))
print(f"[load] score_features={score_features.shape}")

# ── 3. Drop columns not seen during training ───────────────────────────────────
DROP_COLS = ["is_recall", "is_safety_alert", "is_field_safety_notice"]
X = score_features.drop(columns=DROP_COLS)
print(f"[features] using {X.shape[1]} columns after dropping {DROP_COLS}")

# ── 4. Predict ─────────────────────────────────────────────────────────────────
y_pred = model.predict(X)
y_prob = model.predict_proba(X)

# ── 5. Map predictions to class labels ────────────────────────────────────────
# Same alphabetical order used by LabelEncoder during training: I→0, II→1, III→2
classes = np.array(["I", "II", "III"])
predicted_labels = classes[y_pred]

# ── 6. Add result columns ──────────────────────────────────────────────────────
score_features["predicted_risk_class"] = predicted_labels
score_features["confidence"]           = y_prob.max(axis=1).round(4)
score_features["label_type"]           = "Extrapolated (not FDA-verified)"

# ── 7. Join human-readable fields from score_merged ───────────────────────────
score_merged = pd.read_csv(
    os.path.join(PROCESSED, "score_merged.csv"),
    usecols=["name", "country", "classification", "manufacturer_id", "name_mfr"]
)

result = pd.concat(
    [score_merged.reset_index(drop=True), score_features[["predicted_risk_class", "confidence", "label_type"]].reset_index(drop=True)],
    axis=1
)

# ── 8. Save ────────────────────────────────────────────────────────────────────
out_path = os.path.join(PROCESSED, "international_scored.csv")
result.to_csv(out_path, index=False)
print(f"[saved] international_scored.csv → {out_path}")

# ── 9. Print summary ───────────────────────────────────────────────────────────
print(f"\n[summary] total rows scored: {len(result):,}")

print("\n--- Predicted Risk Class Distribution ---")
print(result["predicted_risk_class"].value_counts().to_string())

print("\n--- Average Confidence per Predicted Class ---")
print(result.groupby("predicted_risk_class")["confidence"].mean().round(4).to_string())

print("\n--- Predicted Risk Class by Top 10 Countries (% share) ---")
top10 = result["country"].value_counts().head(10).index
top10_df = result[result["country"].isin(top10)]
breakdown = (
    top10_df.groupby(["country", "predicted_risk_class"])
    .size()
    .unstack(fill_value=0)
)
breakdown["total"] = breakdown.sum(axis=1)
for col in classes:
    if col in breakdown.columns:
        breakdown[f"{col}_%"] = (breakdown[col] / breakdown["total"] * 100).round(1)
print(breakdown.sort_values("total", ascending=False).to_string())
