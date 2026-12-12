
import json
import shutil
from pathlib import Path


def load_json(path: Path):
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    eval_path = Path("metrics/eval_metrics.json")
    best_path = Path("metrics/best_metrics.json")
    model_path = Path("models/random_forest.pkl")
    prod_model_path = Path("models/production_model.pkl")

    # Vérifier que le modèle et les métriques existent
    if not eval_path.exists() or not model_path.exists():
        print("Aucun modèle ou métrique trouvé. Déploiement ignoré.")
        return

    # Lire l'accuracy actuelle
    eval_metrics = load_json(eval_path)
    current_acc = float(eval_metrics["accuracy"])

    # Lire la meilleure accuracy précédente
    best_metrics = load_json(best_path)

    if best_metrics is None:
        best_acc = -1.0
    else:
        best_acc = float(best_metrics["best_accuracy"])

    print(f"Accuracy actuelle : {current_acc:.4f}")
    print(f"Meilleure accuracy précédente : {best_acc:.4f}")

    # Comparer les performances
    if current_acc > best_acc:
        print("Nouveau meilleur modèle détecté. Déploiement en production...")

        prod_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model_path, prod_model_path)

        new_best = {
            "best_accuracy": current_acc,
            "source_eval_metrics": eval_path.as_posix(),
            "source_model": model_path.as_posix()
        }

        best_path.parent.mkdir(parents=True, exist_ok=True)

        with best_path.open("w", encoding="utf-8") as f:
            json.dump(new_best, f, indent=4)

        print(f"Modèle de production mis à jour : {prod_model_path}")
        print(f"Meilleures métriques mises à jour : {best_path}")

    else:
        print("Accuracy non améliorée. Aucun déploiement effectué.")


if __name__ == "__main__":
    main()
