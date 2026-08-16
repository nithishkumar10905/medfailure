import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS = os.path.join(os.path.dirname(__file__), "..", "outputs", "models")
os.makedirs(MODELS, exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────────
train = pd.read_csv(os.path.join(PROCESSED, "train_merged.csv"))
score = pd.read_csv(os.path.join(PROCESSED, "score_merged.csv"))

print(f"[load] train={len(train):,}  score={len(score):,}")

# ── Label encoding ─────────────────────────────────────────────────────────────
CAT_COLS = ["classification", "parent_company"]

encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    train[col] = train[col].fillna("Unknown").astype(str)
    score[col] = score[col].fillna("Unknown").astype(str)

    le.fit(train[col])
    train[col] = le.transform(train[col])

    known = set(le.classes_)
    score[col] = score[col].apply(lambda x: le.transform([x])[0] if x in known else -1)

    encoders[col] = le
    joblib.dump(le, os.path.join(MODELS, f"le_{col}.joblib"))

print(f"[encoders] fitted and saved for: {CAT_COLS}")

# ── TF-IDF on description + reason ────────────────────────────────────────────
def combine_text(df):
    return (df["description"].fillna("") + " " + df["reason"].fillna("")).str.strip()

tfidf = TfidfVectorizer(max_features=100, stop_words="english")
tfidf.fit(combine_text(train))
joblib.dump(tfidf, os.path.join(MODELS, "tfidf_text.joblib"))

train_tfidf = pd.DataFrame(
    tfidf.transform(combine_text(train)).toarray(),
    columns=[f"tfidf_{v}" for v in tfidf.get_feature_names_out()],
    index=train.index,
)
score_tfidf = pd.DataFrame(
    tfidf.transform(combine_text(score)).toarray(),
    columns=[f"tfidf_{v}" for v in tfidf.get_feature_names_out()],
    index=score.index,
)

print(f"[tfidf] fitted on train, transformed both — {train_tfidf.shape[1]} features")

# ── Assemble feature tables ────────────────────────────────────────────────────
TRAIN_COLS = ["classification", "parent_company", "manufacturer_recall_history",
              "is_resolved", "implanted_known"]

SCORE_COLS = TRAIN_COLS + ["is_recall", "is_safety_alert", "is_field_safety_notice"]

train_features = pd.concat([train[TRAIN_COLS].reset_index(drop=True), train_tfidf], axis=1)
score_features = pd.concat([score[SCORE_COLS].reset_index(drop=True), score_tfidf], axis=1)

# ── Save ───────────────────────────────────────────────────────────────────────
train_features.to_csv(os.path.join(PROCESSED, "train_features.csv"), index=False)
score_features.to_csv(os.path.join(PROCESSED, "score_features.csv"), index=False)

print(f"\n[train_features] shape={train_features.shape}")
print(train_features.columns.tolist())
print(f"\n[score_features] shape={score_features.shape}")
print(score_features.columns.tolist())
