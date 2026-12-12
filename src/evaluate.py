
import os
import json
import yaml
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Charger les parametres
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# 2. Charger les donnees
data = pd.read_csv("data/iris_preprocessed.csv")

X = data.drop(columns=["target"])
y = data["target"]

# 3. Refaire la meme separation train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
    stratify=y
)

# 4. Charger le modele entraine
model = joblib.load("models/random_forest.pkl")

# 5. Effectuer les predictions sur les donnees de test
y_pred = model.predict(X_test)

# 6. Calculer les metriques
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "f1_score": f1_score(y_test, y_pred, average="weighted"),
    "classification_report": classification_report(
        y_test, y_pred, output_dict=True
    ),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
}

# 7. Sauvegarder les resultats
os.makedirs("metrics", exist_ok=True)

with open("metrics/eval_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Evaluation terminee avec succes !")
print("Accuracy :", metrics["accuracy"])
print("F1-score :", metrics["f1_score"])
print("Classification report :", metrics["classification_report"])
print("Confusion matrix :", metrics["confusion_matrix"])
