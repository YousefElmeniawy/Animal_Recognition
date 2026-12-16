from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

def evaluate_model(model, X_test, y_test, class_names, output_dir="reports"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    report = classification_report(y_test, pred, target_names=class_names, output_dict=True, zero_division=0)
    result = {"accuracy": float(accuracy_score(y_test, pred)), "classification_report": report}
    if probabilities is not None and len(set(y_test)) > 1:
        try: result["roc_auc_ovr"] = float(roc_auc_score(y_test, probabilities, multi_class="ovr"))
        except ValueError: pass
    matrix = confusion_matrix(y_test, pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(8, 6)); sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(output / "confusion_matrix.png", dpi=150); plt.close()
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
