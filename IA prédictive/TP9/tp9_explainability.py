import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from dowhy import CausalModel

# --- 1. Importance des variables (XGBoost) ---
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# Visualisation importance (Gain)
plt.figure(figsize=(10, 8))
xgb.plot_importance(model, importance_type="gain", max_num_features=10)
plt.title("Importance des variables (Gain)")
plt.savefig('feature_importance_gain.png')

# --- 3. SHAP Values ---
print("\nCalcul des valeurs SHAP...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
plt.title("SHAP Summary Plot")
plt.savefig('shap_summary.png')

# --- 4. Causalité avec DoWhy ---
print("\nAnalyse Causale avec DoWhy...")
n = 1000
rng = np.random.default_rng(42)
income = rng.normal(50000, 10000, size=n)
treatment = (income > 55000).astype(int)
spend = 1000 + 0.02 * income + 500 * treatment + rng.normal(0, 100, size=n)

df_causal = pd.DataFrame({
    "income": income,
    "treatment": treatment,
    "spend": spend
})

model_causal = CausalModel(
    data=df_causal,
    treatment="treatment",
    outcome="spend",
    common_causes=["income"]
)

identified_estimand = model_causal.identify_effect()
estimate = model_causal.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
print(f"Effet causal estimé : {estimate.value:.2f}")

print("\nTP9 terminé. Résultats sauvegardés dans le dossier local.")
