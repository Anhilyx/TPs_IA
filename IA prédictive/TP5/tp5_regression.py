from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Partie 1 : Premiers pas en régression ---
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

reg = DecisionTreeRegressor(random_state=42)
reg.fit(X_train, y_train)

preds = reg.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = root_mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)

metrics_df = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Value": [mae, rmse, r2]
})
print("Métriques DecisionTreeRegressor (California Housing) :")
print(metrics_df)

# --- Partie 2 : Validation croisée ---
def evaluate_model(model, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, scoring="neg_root_mean_squared_error", cv=kf)
    return -scores.mean()

models = {
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=10, random_state=42), # Small n_estimators for speed
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

comparison = {}
for name, model in models.items():
    comparison[name] = evaluate_model(model, X_train, y_train)

print("\nComparaison RMSE moyen (CV=5) :")
print(pd.Series(comparison))

# --- Partie 3 : Focus sur max_depth ---
depth_results = []
for depth in range(2, 11):
    reg_d = DecisionTreeRegressor(max_depth=depth, random_state=42)
    rmse_cv = evaluate_model(reg_d, X_train, y_train)
    depth_results.append({"max_depth": depth, "rmse_cv": rmse_cv})

depth_df = pd.DataFrame(depth_results)
plt.figure(figsize=(8, 5))
plt.plot(depth_df['max_depth'], depth_df['rmse_cv'], marker='o')
plt.xlabel('max_depth')
plt.ylabel('RMSE (CV)')
plt.title('Impact de max_depth sur le RMSE')
plt.savefig('max_depth_impact.png')

# Visualisation sur dataset synthétique
rng = np.random.RandomState(0)
X_syn = np.sort(5 * rng.rand(200, 1), axis=0)
y_syn = np.sin(X_syn).ravel()
y_syn += 0.5 * (rng.rand(200) - 0.5)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, depth in zip(axes.ravel(), [2, 4, 6, 10]):
    reg_s = DecisionTreeRegressor(max_depth=depth, random_state=42)
    reg_s.fit(X_syn, y_syn)
    ax.scatter(X_syn, y_syn, s=10, label="Données")
    ax.plot(X_syn, reg_s.predict(X_syn), color="red", label="Prédiction")
    ax.set_title(f"max_depth = {depth}")
    ax.legend()

plt.tight_layout()
plt.savefig('synthetic_regression.png')

print("\nGraphiques sauvegardés dans le dossier local.")
