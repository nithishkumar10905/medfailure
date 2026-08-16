# %% Imports
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("../outputs/figures", exist_ok=True)

# %% Load data
devices = pd.read_csv("../data/raw/devices.csv")
manufacturers = pd.read_csv("../data/raw/manufacturers.csv", encoding="utf-8")
events = pd.read_csv("../data/raw/events.csv")

# %% Helper: missing value summary + chart
def missing_summary(df, name):
    print(f"\n--- {name} ---")
    print(f"Shape: {df.shape}")
    miss = (df.isnull().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    print(miss.to_string())

    if not miss.empty:
        fig, ax = plt.subplots(figsize=(8, max(3, len(miss) * 0.4)))
        miss.plot(kind="barh", ax=ax)
        ax.set_xlabel("Missing (%)")
        ax.set_title(f"{name} — Missing Values")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(f"../outputs/figures/{name.lower()}_missing.png", dpi=150)
        plt.show()

# %% Missing value analysis
missing_summary(devices, "devices")
missing_summary(manufacturers, "manufacturers")
missing_summary(events, "events")

# %% Standardize risk_class
risk_map = {"1": "I", "2": "II", "3": "III", "I": "I", "II": "II", "III": "III"}
devices["risk_class_clean"] = devices["risk_class"].astype(str).str.strip().map(risk_map)

print(devices["risk_class_clean"].value_counts(dropna=False))

# %% Plot: distribution of risk_class_clean
fig, ax = plt.subplots(figsize=(6, 4))
devices["risk_class_clean"].value_counts().plot(kind="bar", ax=ax)
ax.set_title("Distribution of risk_class_clean")
ax.set_xlabel("Risk Class")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
fig.savefig("../outputs/figures/risk_class_distribution.png", dpi=150)
plt.show()

# %% USA vs rest-of-world risk_class_clean coverage
usa = devices[devices["country"] == "US"]["risk_class_clean"]
rest = devices[devices["country"] != "US"]["risk_class_clean"]

print(f"USA coverage:    {usa.notna().mean() * 100:.2f}%")
print(f"Other countries: {rest.notna().mean() * 100:.2f}%")

# %% Plot: % devices with non-null risk_class_clean by top 15 countries
top15 = devices["country"].value_counts().head(15).index
df_top15 = devices[devices["country"].isin(top15)].copy()

coverage = (
    df_top15.groupby("country")["risk_class_clean"]
    .apply(lambda x: x.notna().mean() * 100)
    .sort_values()
)

fig, ax = plt.subplots(figsize=(8, 6))
coverage.plot(kind="barh", ax=ax)
ax.set_xlabel("% Devices with Non-null risk_class_clean")
ax.set_title("Risk Class Coverage — Top 15 Countries by Device Count")
plt.tight_layout()
fig.savefig("../outputs/figures/risk_class_coverage_by_country.png", dpi=150)
plt.show()
