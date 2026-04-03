import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# --- 1. Entropie ---
def entropy(p_dist):
    p = np.array(p_dist, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

res1 = f"Entropie pièce équilibrée : {entropy([0.5, 0.5])} bits\n"
res2 = f"Entropie dé équilibré : {entropy([1/6]*6):.4f} bits\n"
print(res1, res2)

# --- 4. Simulation Urgences ---
np.random.seed(42)
jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
N = 1092
day_index = np.tile(np.arange(7), 156)
effet_jour = {0: 0.1, 1: 0.0, 2: -0.1, 3: -0.05, 4: 0.0, 5: 0.15, 6: 0.2}
temperatures = np.random.rand(N) * 30
grippe = np.random.binomial(1, 0.2, size=N)

log_lambda = np.log(100) + np.array([effet_jour[d] for d in day_index]) + 0.02 * temperatures + 0.693 * grippe
arrivees = np.random.poisson(np.exp(log_lambda))

df = pd.DataFrame({
    "Jour": [jours[i] for i in day_index],
    "Température": temperatures,
    "Grippe": grippe,
    "Arrivées": arrivees
})

def entropy_of(series):
    p = series.value_counts(normalize=True)
    return -np.sum(p * np.log2(p))

H_Y = entropy_of(df["Arrivées"])
H_Y_grippe = df.groupby("Grippe")["Arrivées"].apply(entropy_of)
H_Y_cond_grippe = (H_Y_grippe * df["Grippe"].value_counts(normalize=True)).sum()
I_Y_grippe = H_Y - H_Y_cond_grippe

res3 = f"\nEntropie H(Arrivées) : {H_Y:.3f} bits\n"
res4 = f"Information Mutuelle I(Arrivées; Grippe) : {I_Y_grippe:.3f} bits\n"
print(res3, res4)

# --- 5. XGBoost Poisson ---
X = pd.get_dummies(df[["Jour", "Température", "Grippe"]], columns=["Jour"])
y = df["Arrivées"]

model_shallow = xgb.XGBRegressor(objective="count:poisson", max_depth=2, n_estimators=50, random_state=42)
model_deep = xgb.XGBRegressor(objective="count:poisson", max_depth=6, n_estimators=50, random_state=42)

model_shallow.fit(X, y)
model_deep.fit(X, y)

mae_s = mean_absolute_error(y, model_shallow.predict(X))
mae_d = mean_absolute_error(y, model_deep.predict(X))
res5 = f"\nMAE Shallow : {mae_s:.2f}\n"
res6 = f"MAE Deep : {mae_d:.2f}\n"
print(res5, res6)

# Sauvegarde des résultats textuels
with open("tp10_results.txt", "w") as f:
    f.write("Résultats TP10 - Théorie de l'Information\n")
    f.write("="*40 + "\n")
    f.write(res1 + res2 + res3 + res4 + res5 + res6)
print("Résultats sauvegardés dans tp10_results.txt")

# Visualisation (Arrivées réelles vs prédites - Échantillon)
plt.figure(figsize=(12, 6))
plt.plot(y[:50].values, label="Réel", marker='o')
plt.plot(model_deep.predict(X[:50]), label="Prédiction Deep", linestyle='--')
plt.title("Prédictions XGBoost (Poisson) vs Réel (50 premiers jours)")
plt.legend()
plt.savefig("predictions_comparison.png")
print("Graphique sauvegardé dans predictions_comparison.png")
