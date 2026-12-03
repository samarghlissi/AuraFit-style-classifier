# src/train.py
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import os
os.chdir(Path(__file__).resolve().parent.parent)

Path("models").mkdir(exist_ok=True)

# 1. Chargement
tr = pd.read_csv("data/processed/features_train.csv")
te = pd.read_csv("data/processed/features_test.csv")
drop = ["path", "label"]
X_train, X_test = tr.drop(columns=drop), te.drop(columns=drop)

le = LabelEncoder().fit(tr["label"])
y_train, y_test = le.transform(tr["label"]), le.transform(te["label"])
print("Classes :", list(le.classes_))
print("Train :", X_train.shape, "| Test :", X_test.shape)

# 2. Les trois modèles
models = {
    "RandomForest": Pipeline([("clf", RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42))]),
    "SVM": Pipeline([("sc", StandardScaler()),
                     ("clf", SVC(C=10, class_weight="balanced", probability=True))]),
    "XGBoost": Pipeline([("clf", XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss"))]),
}

# 3. Comparaison par validation croisée (sur le train uniquement)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
    results[name] = scores.mean()
    print(f"{name}: F1 macro (validation croisée) = {scores.mean():.3f} +/- {scores.std():.3f}")

# 4. Test final avec le meilleur modèle
best_name = max(results, key=results.get)
best = models[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
print("\nMeilleur modèle :", best_name)
print(classification_report(y_test, pred, target_names=le.classes_))

# 5. Matrice de confusion
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=le.classes_, xticks_rotation=20)
plt.title(f"Matrice de confusion - {best_name}")
plt.savefig("models/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# 6. Importance des features
imp = permutation_importance(best, X_test, y_test, n_repeats=10, random_state=42)
top = pd.Series(imp.importances_mean, index=X_train.columns).nlargest(15)
top.sort_values().plot.barh(title="Top 15 des features les plus importantes")
plt.tight_layout()
plt.savefig("models/importance.png", dpi=150)
plt.close()

# 7. Sauvegarde du modèle
joblib.dump({"model": best, "encoder": le, "columns": list(X_train.columns)},
            "models/style_classifier.joblib")
print("\nSauvegardé : models/style_classifier.joblib, confusion_matrix.png, importance.png")
# Sauvegarde des résultats dans un fichier texte
with open("models/results.txt", "w", encoding="utf-8") as f:
    f.write("Validation croisée (F1 macro) :\n")
    for name, score in results.items():
        f.write(f"  {name}: {score:.3f}\n")
    f.write(f"\nMeilleur modèle : {best_name}\n\n")
    f.write(classification_report(y_test, pred, target_names=le.classes_))
