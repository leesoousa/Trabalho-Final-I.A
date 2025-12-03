import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

# Caminhos
base = Path(__file__).parent
data_path = base / "dataset.csv"
out_dir = base / "output"
out_dir.mkdir(exist_ok=True)

# Carregar dados
df = pd.read_csv(data_path)
label_map = {"iniciante": 0, "intermediaria": 1, "avancada": 2}
inv_label_map = {v: k for k, v in label_map.items()}
df["nivel_encoded"] = df["nivel"].map(label_map)

X = df[["idade", "distancia_semana", "frequencia", "pace", "tempo_treino_meses"]].values
y = df["nivel_encoded"].values

# Normalização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, out_dir / "scaler.joblib")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, stratify=y, random_state=42
)

# Modelos
models = {
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
}

results = {}

# Treinar e avaliar
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, preds)
    cr_text = classification_report(
        y_test, preds, zero_division=0,
        target_names=["iniciante", "intermediaria", "avancada"]
    )

    joblib.dump(model, out_dir / f"{name}.joblib")

    results[name] = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": cr_text
    }

# Gerar matriz de confusão
for name, info in results.items():
    cm = np.array(info["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["iniciante", "intermediaria", "avancada"])
    ax.set_yticklabels(["iniciante", "intermediaria", "avancada"])

    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_{name}.png")
    plt.close(fig)

# ROC Multiclasse
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        continue

    fpr = {}
    tpr = {}
    roc_auc = {}

    for i in range(3):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    results[name]["roc_auc"] = {str(k): float(v) for k, v in roc_auc.items()}
    results[name]["roc_auc_macro"] = float(np.mean(list(roc_auc.values())))

    plt.figure(figsize=(6, 5))
    colors = ["aqua", "darkorange", "cornflowerblue"]

    for i, c in zip(range(3), colors):
        plt.plot(fpr[i], tpr[i], color=c, lw=2, label=f"AUC class {i} = {roc_auc[i]:.2f}")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.title(f"ROC Curve - {name}")
    plt.tight_layout()
    plt.savefig(out_dir / f"roc_{name}.png")
    plt.close()

# Salvar resultados
with open(out_dir / "results.json", "w", encoding="utf8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("Tudo pronto! Resultados salvos em /output")
