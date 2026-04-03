import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sklearn.datasets import load_breast_cancer

# 1. Charger les données
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Split train/test (80/20)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Split train/validation (80/20 du train_full)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

def train_and_plot(learning_rate, n_estimators=1000, title=""):
    model = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=20
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False
    )

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n--- {title} ---")
    print(f"Learning Rate: {learning_rate}")
    print(f"Accuracy test: {acc:.4f}")
    print(f"Meilleur nombre d'arbres: {model.best_iteration + 1}")

    evals_result = model.evals_result()
    train_logloss = evals_result["validation_0"]["logloss"]
    val_logloss = evals_result["validation_1"]["logloss"]

    plt.figure(figsize=(8, 4))
    plt.plot(train_logloss, label="Train logloss")
    plt.plot(val_logloss, label="Validation logloss")
    plt.axvline(model.best_iteration, color="r", linestyle="--", label="Best iteration")
    plt.xlabel("Nombre d'arbres")
    plt.ylabel("Logloss")
    plt.title(f"XGBoost Learning Curves ({title})")
    plt.legend()
    plt.savefig(f'learning_curve_{learning_rate}.png')

# Expérimentations
train_and_plot(0.1, title="Défaut")
train_and_plot(0.01, title="Lent")
train_and_plot(0.5, title="Rapide")

print("\nGraphiques sauvegardés dans le dossier local.")
