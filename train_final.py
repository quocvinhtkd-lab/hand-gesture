import pandas as pd, joblib
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/gestures.csv")
feat = [c for c in df.columns if c.startswith("f")]
le = LabelEncoder(); y = le.fit_transform(df["label"])
svm = SVC(probability=True, random_state=42).fit(df[feat].values, y)
joblib.dump(svm, "models/svm.pkl")
joblib.dump(le, "models/label_encoder.pkl")
print("Saved models/svm.pkl, classes:", list(le.classes_))
