
from matplotlib import cm
import numpy as np
import pandas as pd
from pprint import pprint

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    ConfusionMatrixDisplay,  
)

CSV_PATH = "ecg_features.csv" 
df = pd.read_csv(CSV_PATH)

assert "label" in df.columns, "ecg_features.csv içinde 'label' sütunu bulunamadı."
feature_cols = [c for c in df.columns if c != "label"]

X = df[feature_cols].values
y = df["label"].values.astype(int)

print(f"[INFO] Örnek sayısı: {len(y)}, Özellik sayısı: {X.shape[1]}")
print("[INFO] Sınıf dağılımı:")
print(df["label"].value_counts(normalize=True).rename("ratio").round(3))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("select", SelectKBest(score_func=f_classif, k="all")), #ANOVA F-testi
    ("svm", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)),#nonlineer
])

param_grid = {
    "select__k": [6, 8, 10, "all"],
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.1, 0.01],
}

gs = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    cv=5,
    scoring="f1",    
    n_jobs=1,        
    verbose=1
)

gs.fit(X_train, y_train)

print("\n[Best Params]")
pprint(gs.best_params_)

best_model = gs.best_estimator_

y_proba = best_model.predict_proba(X_test)[:, 1]
y_pred  = (y_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n[Test Metrics]")
print(f"Accuracy : {acc:.4f}")
print(f"ROC AUC  : {auc:.4f}")
print(classification_report(y_test, y_pred, digits=3))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


selector = best_model.named_steps["select"]
support_mask = selector.get_support()  
selected_features = np.array(feature_cols)[support_mask].tolist()

print("\n[Selected Features]")
print(selected_features)

from joblib import dump
import json

MODEL_PATH = "svm_feature_pipeline.joblib"
META_PATH  = "svm_feature_pipeline.meta.json"

meta = {
    "feature_cols": feature_cols,   
    "threshold": 0.5,             
    "notes": "SVM + StandardScaler + SelectKBest pipeline (RBF)."
}

dump(best_model, MODEL_PATH)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"[INFO] Model kaydedildi: {MODEL_PATH}")
print(f"[INFO] Meta kaydedildi : {META_PATH}")

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, color="tab:red", label=f"ROC Eğrisi (AUC = {roc_auc:.3f})")
plt.plot([0,1],[0,1], linestyle="--", color="gray")
plt.xlabel("Yanlış Pozitif Oranı (FPR)")
plt.ylabel("Doğru Pozitif Oranı (TPR)")
plt.title("SVM Modeli ROC Eğrisi", fontweight='bold')
plt.legend()
plt.show()



