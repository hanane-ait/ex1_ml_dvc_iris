
import json
from pathlib import Path


def load_json(path):
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    train_metrics = load_json("metrics/train_metrics.json")
    eval_metrics = load_json("metrics/eval_metrics.json")

    lines = [
        "# Rapport CML - Pipeline Iris",
        "",
        "## Résumé des métriques",
        "",
    ]

    if train_metrics:
        lines.extend([
            "### Entraînement",
            f"- Accuracy : `{train_metrics.get('accuracy', 'N/A')}`",
            f"- F1-score : `{train_metrics.get('f1_score', 'N/A')}`",
            "",
        ])

    if eval_metrics:
        lines.extend([
            "### Évaluation",
            f"- Accuracy : `{eval_metrics.get('accuracy', 'N/A')}`",
            f"- F1-score : `{eval_metrics.get('f1_score', 'N/A')}`",
            "",
        ])

    class_report = eval_metrics.get("classification_report", {})

    if isinstance(class_report, dict) and class_report:
        lines.extend([
            "## Rapport de classification",
            "",
            "| Classe | Precision | Recall | F1-score | Support |",
            "|---|---:|---:|---:|---:|",
        ])

        for label, values in class_report.items():
            if isinstance(values, dict) and "precision" in values:
                lines.append(
                    f"| {label} | "
                    f"{values.get('precision', 0):.3f} | "
                    f"{values.get('recall', 0):.3f} | "
                    f"{values.get('f1-score', 0):.3f} | "
                    f"{values.get('support', 0)} |"
                )

        lines.append("")

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    md_path = reports_dir / "cml_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Rapport CML généré dans {md_path}")


if __name__ == "__main__":
    main()
