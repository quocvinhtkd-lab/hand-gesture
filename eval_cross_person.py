import os
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/gestures.csv")
feat = [c for c in df.columns if c.startswith("f")]
people = sorted(df["person"].unique())
print("Nguoi trong dataset:", people)

def make_models():
    return {
        "KNN": KNeighborsClassifier(5),
        "SVM": SVC(),
        "RandomForest": RandomForestClassifier(200, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                             early_stopping=True, random_state=42),
    }

# Leave-one-person-out: mỗi lần giữ 1 người làm test, các người còn lại train
rows, last_cm = [], None
for test_p in people:
    tr, te = df[df.person != test_p], df[df.person == test_p]
    if tr.person.nunique() < 1 or len(te) == 0:
        continue
    Xtr, ytr = tr[feat].values, tr["label"].values
    Xte, yte = te[feat].values, te["label"].values
    for name, m in make_models().items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"test_person": test_p, "model": name,
                     "accuracy": accuracy_score(yte, p),
                     "macro_f1": f1_score(yte, p, average="macro")})
        if name == "MLP":
            print(f"\n=== MLP, test tren '{test_p}' (train: {sorted(tr.person.unique())}) ===")
            print(classification_report(yte, p, digits=3))
            labels = sorted(df["label"].unique())
            cm = confusion_matrix(yte, p, labels=labels)
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                        xticklabels=labels, yticklabels=labels)
            plt.xlabel("Predicted"); plt.ylabel("True")
            plt.title(f"Cross-person CM (MLP, test={test_p})")
            plt.tight_layout()
            plt.savefig(f"results/cm_cross_{test_p}.png", dpi=200)
            plt.close()

res = pd.DataFrame(rows)
res.to_csv("results/cross_person.csv", index=False)
print("\n", res.pivot(index="model", columns="test_person", values="accuracy").round(4))
print("\nTrung binh theo mo hinh:\n", res.groupby("model")[["accuracy", "macro_f1"]].mean().round(4))
