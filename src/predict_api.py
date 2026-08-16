r"""
Run:
    cd C:\Users\Admin\medfailure
    python src/predict_api.py

Test (PowerShell):
    $body = @{
        device_name       = "Cardiac Monitor X1"
        classification    = "Cardiovascular"
        manufacturer_name = "Acme Medical"
        country           = "USA"
        description       = "implantable cardiac monitoring device"
        reason            = "battery failure reported"
    } | ConvertTo-Json

    Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method POST `
        -ContentType "application/json" -Body $body

Test (curl):
    curl -X POST http://127.0.0.1:5000/predict \
         -H "Content-Type: application/json" \
         -d "{\"device_name\":\"Cardiac Monitor X1\",\"classification\":\"Cardiovascular\",\"manufacturer_name\":\"Acme Medical\",\"country\":\"USA\",\"description\":\"implantable cardiac monitoring device\",\"reason\":\"battery failure reported\"}"
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from xgboost import XGBClassifier

BASE    = os.path.join(os.path.dirname(__file__), "..")
MODELS  = os.path.join(BASE, "outputs", "models")
RAW     = os.path.join(BASE, "data", "raw")

app = Flask(__name__)

# ── Startup: load artifacts ────────────────────────────────────────────────────
print("[startup] loading model and encoders ...")

model = XGBClassifier()
model.load_model(os.path.join(MODELS, "risk_classifier.json"))

le_classification  = joblib.load(os.path.join(MODELS, "le_classification.joblib"))
le_parent_company  = joblib.load(os.path.join(MODELS, "le_parent_company.joblib"))
tfidf              = joblib.load(os.path.join(MODELS, "tfidf_text.joblib"))

CLASSES      = np.array(["I", "II", "III"])   # alphabetical, matches training
TFIDF_COLS   = [f"tfidf_{v}" for v in tfidf.get_feature_names_out()]
FEATURE_COLS = (
    ["classification", "parent_company", "manufacturer_recall_history",
     "is_resolved", "implanted_known"]
    + TFIDF_COLS
)

# ── Startup: build manufacturer lookup tables ──────────────────────────────────
print("[startup] building manufacturer recall history lookup ...")

devices       = pd.read_csv(os.path.join(RAW, "devices.csv"),
                            usecols=["id", "manufacturer_id"])
events        = pd.read_csv(os.path.join(RAW, "events.csv"),
                            usecols=["device_id"])
manufacturers = pd.read_csv(os.path.join(RAW, "manufacturers.csv"),
                            usecols=["id", "name", "parent_company"],
                            encoding="utf-8")

event_counts = (
    events.groupby("device_id").size().reset_index(name="event_count")
    .merge(devices.rename(columns={"id": "device_id"}), on="device_id", how="left")
    .groupby("manufacturer_id")["event_count"].sum()
)
# {manufacturer_id -> recall_count}
recall_by_mfr_id: dict = event_counts.to_dict()

# {lowercase name -> (manufacturer_id, parent_company)}
mfr_lookup: dict = {
    str(row["name"]).lower(): (row["id"], row.get("parent_company", None))
    for _, row in manufacturers.iterrows()
}

print("[startup] ready\n")

# ── Helpers ────────────────────────────────────────────────────────────────────
def encode_cat(le, value: str) -> int:
    return int(le.transform([value])[0]) if value in set(le.classes_) else -1


def build_feature_vector(data: dict) -> pd.DataFrame:
    classification  = str(data.get("classification") or "Unclassified")
    description     = str(data.get("description") or "")
    reason          = str(data.get("reason") or "")
    manufacturer_name = str(data.get("manufacturer_name") or "")

    # Manufacturer lookup
    mfr_key = manufacturer_name.lower()
    mfr_id, parent_company_raw = mfr_lookup.get(mfr_key, (None, None))
    parent_company = str(parent_company_raw) if parent_company_raw else "Independent"
    recall_history = int(recall_by_mfr_id.get(mfr_id, 0)) if mfr_id else 0

    enc_classification = encode_cat(le_classification, classification)
    enc_parent_company = encode_cat(le_parent_company, parent_company)

    text_vec = tfidf.transform([f"{description} {reason}".strip()]).toarray()[0]

    row = (
        [enc_classification, enc_parent_company, recall_history, 0, 0]
        + text_vec.tolist()
    )
    return pd.DataFrame([row], columns=FEATURE_COLS)


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head><title>MedFailure Risk Predictor</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 600px; margin: 40px auto; padding: 0 20px; }
        input, textarea { width: 100%; padding: 8px; margin: 4px 0 12px; box-sizing: border-box; }
        button { background: #0073bb; color: white; padding: 10px 24px; border: none; cursor: pointer; border-radius: 4px; }
        pre { background: #f4f4f4; padding: 16px; border-radius: 4px; white-space: pre-wrap; }
    </style>
    </head>
    <body>
    <h2>Medical Device Failure Risk Predictor</h2>
    <form id="form">
        <label>Device Name</label>
        <input name="device_name" placeholder="e.g. Cardiac Monitor X1" required />
        <label>Classification</label>
        <input name="classification" placeholder="e.g. Cardiovascular" />
        <label>Manufacturer Name</label>
        <input name="manufacturer_name" placeholder="e.g. Acme Medical" />
        <label>Country</label>
        <input name="country" placeholder="e.g. USA" required />
        <label>Description</label>
        <textarea name="description" rows="3" placeholder="Device description..."></textarea>
        <label>Reason</label>
        <textarea name="reason" rows="3" placeholder="Reason for report..."></textarea>
        <button type="submit">Predict Risk Class</button>
    </form>
    <h3>Result</h3>
    <pre id="result">—</pre>
    <script>
        document.getElementById('form').addEventListener('submit', async e => {
            e.preventDefault();
            const fd = new FormData(e.target);
            const body = Object.fromEntries(fd.entries());
            const res = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(body)
            });
            const data = await res.json();
            document.getElementById('result').textContent = JSON.stringify(data, null, 2);
        });
    </script>
    </body></html>
    """


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    required = ["device_name", "country", "description", "reason"]
    missing  = [f for f in required if not data.get(f)]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    X = build_feature_vector(data)

    pred_idx  = int(model.predict(X)[0])
    proba     = model.predict_proba(X)[0]
    pred_class = CLASSES[pred_idx]
    confidence = round(float(proba.max()), 4)

    # Top 5 feature contributions: global importance × non-zero feature flag
    importances = model.feature_importances_
    nonzero_mask = (X.values[0] != 0).astype(float)
    contrib = importances * nonzero_mask
    top5_idx = contrib.argsort()[::-1][:5]
    top5 = [
        {"feature": FEATURE_COLS[i], "importance": round(float(importances[i]), 6)}
        for i in top5_idx if contrib[i] > 0
    ]

    label_type = "ground_truth-derived" if data.get("country") == "USA" else "extrapolated"

    return jsonify({
        "predicted_risk_class": pred_class,
        "confidence": confidence,
        "label_type": label_type,
        "top_feature_contributions": top5,
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000)
