import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# 1. Chargement du dataset Adult Income
print("Chargement du dataset Adult Income...")
adult = fetch_openml(name="adult", version=2, as_frame=True, parser='auto')
X = adult.data
y = adult.target

# Prétraitement de la cible
y = (y == '>50K').astype(int)

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()

# Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('selector', SelectKBest(f_classif, k=10)),
    ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\nEntraînement du pipeline...")
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
report = classification_report(y_test, y_pred)
print(report)

# Sauvegarde des résultats
with open("classification_results.txt", "w") as f:
    f.write("Résultats TP8 - Adult Income Classification\n")
    f.write("="*40 + "\n")
    f.write(report)
print("Rapport de classification sauvegardé dans classification_results.txt")

# Visualisation simple (Importance des variables sélectionnées)
selector = pipeline.named_steps['selector']
mask = selector.get_support()
# Récupération des noms de colonnes après préprocessing
cat_names = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_cols)
all_feature_names = np.concatenate([num_cols, cat_names])
selected_features = all_feature_names[mask]

plt.figure(figsize=(10, 6))
importances = pipeline.named_steps['classifier'].feature_importances_
plt.barh(selected_features, importances)
plt.title("Importance des 10 variables sélectionnées")
plt.tight_layout()
plt.savefig("feature_importances.png")
print("Graphique sauvegardé dans feature_importances.png")
