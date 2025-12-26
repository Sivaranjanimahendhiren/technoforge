
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import LabelEncoder

train = pd.read_csv("data/train.csv")
interactions = pd.read_csv("data/interactions.csv")
test = pd.read_csv("data/test.csv")

print("Data loaded successfully!")
print(f"Train shape: {train.shape}, Interactions shape: {interactions.shape}, Test shape: {test.shape}\n")

for col in ["service_date", "interaction_date"]:
    if col in interactions.columns:
        interactions[col] = pd.to_datetime(interactions[col], dayfirst=True)
train["service_date"] = pd.to_datetime(train["service_date"], dayfirst=True)
test["service_date"] = pd.to_datetime(test["service_date"], dayfirst=True)

interactions["days_gap"] = (interactions["service_date"] - interactions["interaction_date"]).dt.days
early_interactions = interactions[interactions["days_gap"] >= 15].sort_values("interaction_date")

agg = early_interactions.groupby(
    ["service_date", "origin_hub_id", "destination_hub_id"], as_index=False
).last()

agg = agg[[
    "service_date", "origin_hub_id", "destination_hub_id",
    "cumulative_commitments", "cumulative_interest_signals",
    "origin_region", "destination_region", "origin_hub_tier", "destination_hub_tier"
]]

agg.columns = [
    "service_date", "origin_hub_id", "destination_hub_id",
    "commitments_15", "interest_15", "origin_region", "destination_region",
    "origin_tier", "destination_tier"
]

train_df = train.merge(agg, on=["service_date", "origin_hub_id", "destination_hub_id"], how="left")
test_df = test.merge(agg, on=["service_date", "origin_hub_id", "destination_hub_id"], how="left")

train_df[["commitments_15", "interest_15"]] = train_df[["commitments_15", "interest_15"]].fillna(0)
test_df[["commitments_15", "interest_15"]] = test_df[["commitments_15", "interest_15"]].fillna(0)

train_df[["origin_region", "destination_region", "origin_tier", "destination_tier"]] = \
    train_df[["origin_region", "destination_region", "origin_tier", "destination_tier"]].fillna("Unknown")
test_df[["origin_region", "destination_region", "origin_tier", "destination_tier"]] = \
    test_df[["origin_region", "destination_region", "origin_tier", "destination_tier"]].fillna("Unknown")

train_df["conversion_ratio"] = train_df["final_service_units"] / (train_df["commitments_15"] + 1)
median_conv = train_df[train_df["commitments_15"] > 0]["conversion_ratio"].median()
print(f"Median conversion ratio (for reference): {median_conv:.3f}")

for df in [train_df, test_df]:
    df["month"] = df["service_date"].dt.month
    df["day_of_week"] = df["service_date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

categorical_cols = ["origin_hub_id", "destination_hub_id",
                    "origin_region", "destination_region",
                    "origin_tier", "destination_tier"]

for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))

    test_vals = test_df[col].astype(str).apply(lambda x: x if x in le.classes_ else le.classes_[0])
    test_df[col] = le.transform(test_vals)

features = [
    "origin_hub_id", "destination_hub_id", "commitments_15", "interest_15",
    "month", "day_of_week", "is_weekend",
    "origin_region", "destination_region", "origin_tier", "destination_tier"
]

X_train = train_df[features]
y_train = train_df["final_service_units"]
X_test = test_df[features]

model = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    max_depth=5,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=10,
    reg_lambda=10,
    min_child_samples=150,
    random_state=42
)

print("Training LightGBM model...")
model.fit(X_train, y_train)
print("Training complete!\n")

predictions = model.predict(X_test)

scale_factor = y_train.mean() / predictions.mean()

predictions = predictions * scale_factor * 0.7  

predictions = np.clip(predictions, 50, 6000) 

predictions = predictions.round().astype(int)

submission = pd.DataFrame({
    "service_key": test["service_key"],
    "final_service_units": predictions
})

submission.to_csv("D:/TechnoForge/submission_file1.csv", index=False)
print(f"Submission saved! Total rows: {len(submission)}")
print("\nFirst 10 predictions:")
print(submission.head(10))
