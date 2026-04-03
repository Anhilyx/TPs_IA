import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import xgboost as xgb

# 1. Préparer l'environnement et charger les données
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print(f"Dimensions : {df.shape}")
print(f"Classes : {data.target_names}")

# 2. Exploration
print("\nValeurs manquantes :", df.isnull().sum().sum())
print("Distribution des classes :\n", df['target'].value_counts(normalize=True))

# 3. Validation
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Decision Tree
dt = DecisionTreeClassifier(max_depth=None, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))

# 5. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# 6. XGBoost
model_xgb = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb))

# 7. Comparer et interpréter
models = {
    "Decision Tree": y_pred_dt,
    "Random Forest": y_pred_rf,
    "XGBoost": y_pred_xgb
}

print("\nSynthèse des performances :")
for name, pred in models.items():
    print(f"--- {name} ---")
    print(classification_report(y_test, pred))

# Visualisation des matrices de confusion
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, (name, pred) in enumerate(models.items()):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
    disp.plot(ax=axes[i], colorbar=False)
    axes[i].set_title(name)

plt.tight_layout()
plt.savefig('confusion_matrices.png')

# Importance des variables (Random Forest)
importances = pd.Series(rf.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print("\nTop 5 Variables (Random Forest) :")
print(importances.head(5))

# 8. Conclusion
with open('conclusion.txt', 'w') as f:
    f.write("Le modèle Random Forest et XGBoost offrent des performances supérieures à l'arbre de décision seul.\n")
    f.write("XGBoost est souvent le plus robuste après réglage fin.\n")
    f.write("Pour une mise en production, je retiendrais XGBoost pour sa performance et sa scalabilité.\n")
