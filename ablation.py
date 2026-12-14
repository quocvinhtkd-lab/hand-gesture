import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/gestures.csv")
feat = [c for c in df.columns if c.startswith("f")]
feat2d = [c for i, c in enumerate(feat) if i % 3 != 2]   # bỏ cột z
for name, cols in [("3D (x,y,z) - 63 features", feat), ("2D (x,y) - 42 features", feat2d)]:
    accs = []
    for p in sorted(df.person.unique()):
        tr, te = df[df.person != p], df[df.person == p]
        m = SVC().fit(tr[cols].values, tr["label"])
        accs.append(accuracy_score(te["label"], m.predict(te[cols].values)))
    print(f"{name}: mean={sum(accs)/len(accs):.4f}  per person={[round(a,4) for a in accs]}")
