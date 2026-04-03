import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

# --- Étape 1 : Chargement et Exploration (TP6.1) ---
print("Chargement du dataset Bike Sharing Demand...")
data = fetch_openml(data_id=42712, as_frame=True, parser='auto')
df = data.frame

# Création d'un index temporel factice car OpenML ne fournit pas toujours les dates exactes au bon format
# Le dataset original a des données horaires sur 2 ans.
df.index = pd.date_range(start="2011-01-01", periods=len(df), freq="h")
serie = df["count"]

plt.figure(figsize=(12, 4))
serie.plot()
plt.title("Demande horaire de vélos (2011-2012)")
plt.savefig("01_exploration_globale.png")

# --- Étape 2 : Décomposition et Stationnarité (TP6.2) ---
print("Décomposition saisonnière...")
decomposition = seasonal_decompose(serie[:24*7*4], model='additive', period=24) # 4 semaines
fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.savefig("02_decomposition.png")

print("Test de Dickey-Fuller :")
result = adfuller(serie.dropna())
print(f"p-value : {result[1]}") # Si < 0.05, la série est stationnaire

# --- Étape 3 : Modèles AR et ARIMA (TP6.3) ---
print("\nEntraînement des modèles sériels...")
split_date = serie.index[int(len(serie) * 0.8)]
train = serie.loc[:split_date]
test = serie.loc[split_date:]

# Baseline Persistance
baseline_pred = test.shift(1).dropna()
baseline_true = test.loc[baseline_pred.index]
rmse_base = root_mean_squared_error(baseline_true, baseline_pred)
print(f"RMSE Baseline : {rmse_base:.2f}")

# ARIMA(2,1,2) - Exemple simplifié
model_arima = ARIMA(train, order=(2,1,2))
model_fit = model_arima.fit()
forecast = model_fit.forecast(steps=24*7) # Prévision sur 1 semaine

plt.figure(figsize=(12, 4))
test[:24*7].plot(label="Réel")
forecast.plot(label="ARIMA(2,1,2)", color="red")
plt.legend()
plt.title("Prévision ARIMA vs Réel (1 semaine)")
plt.savefig("03_forecast_arima.png")

# --- Étape 4 : Approches supervisées (TP6.4) ---
print("\nApproches supervisées...")
df_feat = serie.to_frame(name="count")
df_feat["hour"] = df_feat.index.hour
df_feat["dayofweek"] = df_feat.index.dayofweek
for lag in [1, 2, 24]:
    df_feat[f"lag_{lag}"] = df_feat["count"].shift(lag)
df_feat = df_feat.dropna()

X = df_feat.drop(columns=["count"])
y = df_feat["count"]

X_train, X_test = X.loc[:split_date], X.loc[split_date:]
y_train, y_test = y.loc[:split_date], y.loc[split_date:]

# Random Forest
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
rmse_rf = root_mean_squared_error(y_test, pred_rf)
print(f"RMSE Random Forest : {rmse_rf:.2f}")

# XGBoost
model_xgb = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model_xgb.fit(X_train, y_train)
pred_xgb = model_xgb.predict(X_test)
rmse_xgb = root_mean_squared_error(y_test, pred_xgb)
print(f"RMSE XGBoost : {rmse_xgb:.2f}")

# Importance des features
plt.figure(figsize=(8, 6))
pd.Series(rf.feature_importances_, index=X.columns).sort_values().plot(kind='barh')
plt.title("Importance des variables (RF)")
plt.savefig("04_feature_importance.png")

print("\nTP6 terminé. Résultats sauvegardés dans le dossier local.")
