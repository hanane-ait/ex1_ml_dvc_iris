
import os
import yaml
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# 1. Charger les paramètres
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# 2. Charger les données prétraitées
data = pd.read_csv("data/iris_preprocessed.csv")

X = data.drop(columns=["target"])
y = data["target"]

# 3. Diviser les données en train et test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
    stratify=y
)

# 4. Créer et entraîner le modèle
model = RandomForestClassifier(
    n_estimators=params["train"]["n_estimators"],
    max_depth=params["train"]["max_depth"],
    random_state=params["train"]["random_state"]
)

model.fit(X_train, y_train)

# 5. Calculer les métriques d'entraînement
y_pred = model.predict(X_train)

metrics = {
    "accuracy": accuracy_score(y_train, y_pred),
    "f1_score": f1_score(y_train, y_pred, average="weighted")
}

# 6. Créer les dossiers nécessaires
os.makedirs("models", exist_ok=True)
os.makedirs("metrics", exist_ok=True)

# 7. Sauvegarder le modèle et les métriques
joblib.dump(model, "models/random_forest.pkl")

with open("metrics/train_metrics.json", "w") as file:
    import json
    json.dump(metrics, file, indent=4)

print("Entrainement termine avec succes !")
print("Metriques :", metrics)
