import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
import shap, os

# 1. load data
df = pd.read_csv(os.path.join("data", "heart.csv"))
X = df.drop(columns=["target"])
y = df["target"]

# 2. fit random forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

# 3. compute shap values
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X)

print("shap_values shape:", np.array(shap_values[1]).shape)
print("feature names length:", len(X.columns))

# 4. ensure equal length and save
importances = np.abs(shap_values[1]).mean(axis=0)
importances = importances[:len(X.columns)]  # trim if extra
importance_df = pd.DataFrame({
    "feature": X.columns[:len(importances)],
    "importance": importances
})
importance_df.to_csv("data/feature_importance.csv", index=False)
print("✅ feature_importance.csv saved OK with", len(importance_df), "rows")
