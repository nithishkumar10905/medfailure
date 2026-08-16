import pandas as pd
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROCESSED, exist_ok=True)

# ── 1. Load ────────────────────────────────────────────────────────────────────
devices = pd.read_csv(os.path.join(RAW, "devices.csv"))
manufacturers = pd.read_csv(os.path.join(RAW, "manufacturers.csv"), encoding="utf-8")
events = pd.read_csv(os.path.join(RAW, "events.csv"))

print(f"[load]  devices={len(devices):,}  manufacturers={len(manufacturers):,}  events={len(events):,}")

# ── 2. Standardize risk_class ──────────────────────────────────────────────────
risk_map = {"1": "I", "2": "II", "3": "III", "I": "I", "II": "II", "III": "III"}
devices["risk_class_clean"] = devices["risk_class"].astype(str).str.strip().map(risk_map)

# ── 3. Split into train_pool / score_pool ──────────────────────────────────────
mask_train = (devices["country"] == "USA") & (devices["risk_class_clean"].notna())
train_pool = devices[mask_train].copy()
score_pool = devices[~mask_train].copy()

train_pool["label_type"] = "ground_truth"
score_pool["label_type"] = "extrapolated"

print(f"[split] train_pool={len(train_pool):,}  score_pool={len(score_pool):,}")

# ── 4. clean_devices ───────────────────────────────────────────────────────────
DROP_DEVICE_COLS = ["quantity_in_commerce", "distributed_to", "code", "number",
                    "risk_class", "slug", "implanted"]

def clean_devices(df):
    df = df.copy()
    df["classification"] = df["classification"].fillna("Unclassified")
    df["description"] = df["description"].fillna("")
    df["implanted_known"] = df["implanted"].notna().astype(int)
    df = df.drop(columns=[c for c in DROP_DEVICE_COLS if c in df.columns])
    return df

train_pool = clean_devices(train_pool)
score_pool = clean_devices(score_pool)

print(f"[clean_devices] train_pool={len(train_pool):,}  score_pool={len(score_pool):,}")

# ── 5. Clean manufacturers ─────────────────────────────────────────────────────
manufacturers["parent_company"] = manufacturers["parent_company"].fillna("Independent")
manufacturers = manufacturers.dropna(subset=["name"])
manufacturers = manufacturers.drop(columns=[c for c in ["representative", "comment", "address"] if c in manufacturers.columns])

print(f"[clean_manufacturers] manufacturers={len(manufacturers):,}")

# ── 6. clean_events ────────────────────────────────────────────────────────────
def clean_events(df):
    df = df.copy()
    df["reason"] = df["reason"].fillna("")
    df["action"] = df["action"].fillna("")
    df["is_resolved"] = df["date_terminated"].notna().astype(int)
    df["is_recall"] = df["type"].str.contains("Recall", na=False).astype(int)
    df["is_safety_alert"] = df["type"].str.contains("Safety alert", na=False).astype(int)
    df["is_field_safety_notice"] = df["type"].str.contains("Field Safety Notice", na=False).astype(int)
    return df

events = clean_events(events)
print(f"[clean_events] events={len(events):,}")

# ── 7. manufacturer_recall_history (full events table) ─────────────────────────
# Count events per device_id, then map through devices to get manufacturer_id
event_counts = events.groupby("device_id").size().reset_index(name="event_count")
device_mfr = devices[["id", "manufacturer_id"]].rename(columns={"id": "device_id"})
event_counts = event_counts.merge(device_mfr, on="device_id", how="left")
mfr_recall_history = (
    event_counts.groupby("manufacturer_id")["event_count"]
    .sum()
    .reset_index(name="manufacturer_recall_history")
)

print(f"[recall_history] manufacturers with events={len(mfr_recall_history):,}")

# ── 8 & 9. Merge function ──────────────────────────────────────────────────────
EVENT_COLS = ["device_id", "reason", "action", "is_resolved",
              "is_recall", "is_safety_alert", "is_field_safety_notice"]

BINARY_FLAGS = ["is_resolved", "is_recall", "is_safety_alert", "is_field_safety_notice"]

def merge_pool(pool, events, manufacturers, mfr_recall_history):
    # Aggregate events to one row per device (take max of binary flags)
    agg = {
        "reason": lambda x: " | ".join(x[x != ""].unique()),
        "action": lambda x: " | ".join(x[x != ""].unique()),
        "is_resolved": "max",
        "is_recall": "max",
        "is_safety_alert": "max",
        "is_field_safety_notice": "max",
    }
    events_agg = events[EVENT_COLS].groupby("device_id").agg(agg).reset_index()

    # Merge events onto devices
    merged = pool.merge(events_agg, left_on="id", right_on="device_id", how="left")
    merged = merged.drop(columns=["device_id"])

    # Re-fill nulls introduced by left join
    merged["reason"] = merged["reason"].fillna("")
    merged["action"] = merged["action"].fillna("")
    for col in BINARY_FLAGS:
        merged[col] = merged[col].fillna(0).astype(int)

    # Merge manufacturer_recall_history
    merged = merged.merge(mfr_recall_history, on="manufacturer_id", how="left")
    merged["manufacturer_recall_history"] = merged["manufacturer_recall_history"].fillna(0).astype(int)

    # Merge manufacturers
    merged = merged.merge(manufacturers, left_on="manufacturer_id", right_on="id",
                          how="left", suffixes=("", "_mfr"))
    merged = merged.drop(columns=["id_mfr"], errors="ignore")

    return merged

train_merged = merge_pool(train_pool, events, manufacturers, mfr_recall_history)
score_merged = merge_pool(score_pool, events, manufacturers, mfr_recall_history)

print(f"[merge] train_merged={len(train_merged):,}  score_merged={len(score_merged):,}")

# ── 10. Save ───────────────────────────────────────────────────────────────────
train_merged.to_csv(os.path.join(PROCESSED, "train_merged.csv"), index=False)
score_merged.to_csv(os.path.join(PROCESSED, "score_merged.csv"), index=False)

print(f"[saved] train_merged.csv and score_merged.csv → data/processed/")
