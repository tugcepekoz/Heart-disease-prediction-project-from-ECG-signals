
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    ConfusionMatrixDisplay
)
from joblib import dump
import matplotlib.pyplot as plt

CSV_PATH   = "ecg_features.csv"  
EPOCHS     = 100
BATCH      = 64
VAL_SPLIT  = 0.15
SEED       = 42
MODEL_PATH = "best_cnn.keras"    
np.random.seed(SEED); tf.random.set_seed(SEED)

df = pd.read_csv(CSV_PATH)
assert "label" in df.columns, "'label' sütunu yok!"
X = df.drop(columns=["label"]).values.astype(np.float32)  # 12 feature
y = df["label"].values.astype(int)

assert X.shape[1] == 12, f"Beklenen 12 özellik, bulundu: {X.shape[1]}"
print(f"[INFO] Toplam örnek: {len(y)}, Özellik sayısı: {X.shape[1]}")
print("[INFO] Sınıf dağılımı:")
print(pd.Series(y).value_counts(normalize=True).round(3))


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
dump(scaler, "scaler.joblib")
print("[INFO] Scaler kaydedildi -> scaler.joblib")

X_train = X_train.reshape((-1, 12, 1))
X_test  = X_test.reshape((-1, 12, 1))

n0, n1 = np.sum(y_train==0), np.sum(y_train==1)
class_weights = {0: (len(y_train)/(2.0*n0)), 1: (len(y_train)/(2.0*n1))}
print("[INFO] Class weights:", class_weights)


def build_cnn(input_shape=(12,1)):
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv1D(16, 7, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="ECG_1D_CNN_on_Features")
    return model

model = build_cnn()
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(name="auc"), "accuracy"]
)
model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=5, min_lr=1e-5),
    keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_auc", mode="max", save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_split=VAL_SPLIT,
    epochs=EPOCHS,
    batch_size=BATCH,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)
print(f"[INFO] En iyi model kaydedildi -> {MODEL_PATH}")


proba_test = model.predict(X_test).ravel()
pred_test  = (proba_test >= 0.5).astype(int)

acc = accuracy_score(y_test, pred_test)
f1  = f1_score(y_test, pred_test)
auc_val = roc_auc_score(y_test, proba_test)

print("\n================= TEST SONUÇLARI =================")
print(f"Accuracy : {acc:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC AUC  : {auc_val:.4f}")
print(classification_report(y_test, pred_test, digits=3))
cm = confusion_matrix(y_test, pred_test)
print("Confusion Matrix:\n", cm)
print("==================================================")

# ================== GRAFİKLER =================
hist_df = pd.DataFrame(history.history)

# 1) Eğitim/Doğrulama Doğruluk
plt.figure(figsize=(6,4))
plt.plot(hist_df["accuracy"], label="Eğitim Doğruluğu")
plt.plot(hist_df["val_accuracy"], label="Doğrulama Doğruluğu")
plt.xlabel("Epok"); plt.ylabel("Doğruluk")
plt.title("CNN(Features) Eğitim/Doğrulama Doğruluk")
plt.legend(); plt.tight_layout()
plt.savefig("cnn_feat_train_val_accuracy.png", dpi=200); plt.show()

# 2) Eğitim/Doğrulama Kayıp
plt.figure(figsize=(6,4))
plt.plot(hist_df["loss"], label="Eğitim Kayıp")
plt.plot(hist_df["val_loss"], label="Doğrulama Kayıp")
plt.xlabel("Epok"); plt.ylabel("Kayıp (BCE)")
plt.title("CNN(Features) Eğitim/Doğrulama Kayıp")
plt.legend(); plt.tight_layout()
plt.savefig("cnn_feat_train_val_loss.png", dpi=200); plt.show()

# 3) Eğitim/Doğrulama AUC
if "auc" in hist_df and "val_auc" in hist_df:
    plt.figure(figsize=(6,4))
    plt.plot(hist_df["auc"], label="Eğitim AUC")
    plt.plot(hist_df["val_auc"], label="Doğrulama AUC")
    plt.xlabel("Epok"); plt.ylabel("AUC")
    plt.title("CNN(Features) Eğitim/Doğrulama AUC")
    plt.legend(); plt.tight_layout()
    plt.savefig("cnn_feat_train_val_auc.png", dpi=200); plt.show()

# 4) ROC (Test)
fpr, tpr, _ = roc_curve(y_test, proba_test)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
plt.plot([0,1], [0,1], linestyle="--", lw=1, color="gray")
plt.xlim([0,1]); plt.ylim([0,1.05])
plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("CNN(Features) Test ROC")
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig("cnn_feat_roc_test.png", dpi=200); plt.show()

# 5) Precision–Recall (Test)
prec, rec, _ = precision_recall_curve(y_test, proba_test)
ap = average_precision_score(y_test, proba_test)
plt.figure(figsize=(6,4))
plt.plot(rec, prec, lw=2, label=f"PR (AP = {ap:.3f})")
plt.xlim([0,1]); plt.ylim([0,1.05])
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("CNN(Features) Test Precision–Recall")
plt.legend(loc="lower left"); plt.tight_layout()
plt.savefig("cnn_feat_pr_test.png", dpi=200); plt.show()

# 6) Karışıklık Matrisi
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Anormal (1)"])
fig, ax = plt.subplots(figsize=(5,4))
disp.plot(values_format='d', cmap="Reds", ax=ax)
plt.title("CNN(Features) Test Karışıklık Matrisi", fontweight='bold')
plt.xlabel("Tahmin Edilen"); plt.ylabel("Gerçek")
plt.tight_layout()
plt.savefig("cnn_feat_confusion_matrix.png", dpi=200); plt.show()

# 7) Duyarlılık / Özgüllük
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
print(f"Duyarlılık (Sensitivity/Recall): {sensitivity:.4f}")
print(f"Özgüllük (Specificity)        : {specificity:.4f}")


