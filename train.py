import os, joblib
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/gestures.csv")
X = df.drop(columns=["person", "label"]).values
le = LabelEncoder()
y = le.fit_transform(df["label"])
joblib.dump(le, "models/label_encoder.pkl")

# Chia 70/15/15
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

models = {
    "KNN": KNeighborsClassifier(5),
    "SVM": SVC(probability=True),
    "RandomForest": RandomForestClassifier(200, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                         early_stopping=True, random_state=42),
}

results = {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    results[name] = accuracy_score(y_te, m.predict(X_te))
    print(f"{name}: {results[name]:.4f}")

pd.Series(results).to_csv("results/model_comparison.csv", header=["accuracy"])

mlp = models["MLP"]
joblib.dump(mlp, "models/mlp.pkl")
pred = mlp.predict(X_te)
print(classification_report(y_te, pred, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(y_te, pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix (MLP)")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=200)

# Loss curve
plt.figure()
plt.plot(mlp.loss_curve_)
plt.xlabel("iteration"); plt.ylabel("loss"); plt.title("MLP training loss")
plt.savefig("results/loss_curve.png", dpi=200)

# So sánh mô hình
plt.figure()
plt.bar(results.keys(), results.values())
plt.ylim(0.8, 1.0); plt.ylabel("accuracy"); plt.title("Model comparison")
plt.savefig("results/model_comparison.png", dpi=200)
print("Saved to results/")
