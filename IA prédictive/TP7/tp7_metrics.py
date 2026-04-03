import numpy as np
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, mean_absolute_error
import matplotlib.pyplot as plt

# --- Exercice 1 : Objectives standards (Classification) ---
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def train_classifier(obj, label):
    model = xgb.XGBClassifier(objective=obj, eval_metric="auc", random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    print(f"Objective {obj} ({label}) - AUC: {auc:.4f}")

train_classifier("binary:logistic", "Standard")
train_classifier("binary:logitraw", "Raw Logits")

# --- Exercice 2 : Métriques métier (Régression) ---
housing = fetch_california_housing()
X_h, y_h = housing.data, housing.target
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_h, y_h, test_size=0.2, random_state=42)

model_reg = xgb.XGBRegressor(objective="reg:squarederror", eval_metric=["rmse", "mae"], early_stopping_rounds=10)
model_reg.fit(X_train_h, y_train_h, eval_set=[(X_train_h, y_train_h), (X_test_h, y_test_h)], verbose=False)

evals = model_reg.evals_result()
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(evals['validation_0']['rmse'], label='Train')
plt.plot(evals['validation_1']['rmse'], label='Test')
plt.title('RMSE')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(evals['validation_0']['mae'], label='Train')
plt.plot(evals['validation_1']['mae'], label='Test')
plt.title('MAE')
plt.legend()
plt.savefig('regression_metrics.png')

# --- Exercice 4 : Objective Personnalisée (Variance Matching) ---
sigma_y2 = np.var(y_train_h)

def variance_matching_obj(preds, dtrain):
    labels = dtrain.get_label()
    n = preds.size
    mean_pred = np.mean(preds)
    var_pred = np.mean((preds - mean_pred) ** 2)
    grad = (4.0 / n) * (var_pred - sigma_y2) * (preds - mean_pred)
    # Blending with MSE gradient for stability and accuracy
    grad += (preds - labels)
    hess = np.full_like(preds, 4.0 / n + 1.0)
    return grad, hess

dtrain = xgb.DMatrix(X_train_h, label=y_train_h)
dtest = xgb.DMatrix(X_test_h, label=y_test_h)

params = {"max_depth": 4, "eta": 0.1, "objective": "reg:squarederror"}
bst = xgb.train(params, dtrain, num_boost_round=100, obj=variance_matching_obj,
                evals=[(dtrain, "train"), (dtest, "test")], verbose_eval=False)

preds_custom = bst.predict(dtest)
print(f"\nVariance Cible : {sigma_y2:.4f}")
print(f"Variance Prédictions (Custom Obj) : {np.var(preds_custom):.4f}")

print("\nTP7 terminé. Résultats sauvegardés dans le dossier local.")
