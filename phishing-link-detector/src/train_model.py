"""
src/train_model.py
------------------
Trains Logistic Regression, Random Forest, and Decision Tree models,
compares their performance, and saves the best model to models/.
"""

import os
import sys
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.tree            import DecisionTreeClassifier
from sklearn.metrics         import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.feature_extractor import extract_features_bulk, FEATURE_NAMES

sns.set_theme(style="whitegrid")
SAVE_DIR   = "notebooks"
MODELS_DIR = "models"
os.makedirs(SAVE_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ── 1. Load & prepare data ────────────────────────────────────────────────────
print("=" * 60)
print("PHISHING LINK DETECTOR — MODEL TRAINING")
print("=" * 60)

df = pd.read_csv("dataset/urls_dataset.csv")
print(f"\n📂  Loaded dataset: {len(df)} samples")

X = extract_features_bulk(df["url"])
y = df["label"].values

# Train / test split (80 / 20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train : {len(X_train)} | Test : {len(X_test)}")

# Feature scaling (required for Logistic Regression)
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ── 2. Define models ──────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=10, random_state=42),
}

results    = {}
roc_data   = {}

print("\n📊  Training models …\n")

for name, model in models.items():
    # Use scaled data for Logistic Regression, raw for tree models
    X_tr = X_train_sc if name == "Logistic Regression" else X_train
    X_te = X_test_sc  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cv_acc  = cross_val_score(model, X_tr, y_train, cv=5, scoring="accuracy").mean()

    results[name] = {
        "model"     : model,
        "accuracy"  : acc,
        "auc"       : auc,
        "cv_acc"    : cv_acc,
        "y_pred"    : y_pred,
        "y_proba"   : y_proba,
        "X_test"    : X_te,
    }
    roc_data[name] = roc_curve(y_test, y_proba)

    print(f"  {name:22s}  Acc={acc:.4f}  AUC={auc:.4f}  CV-Acc={cv_acc:.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=["Legitimate", "Phishing"]))


# ── 3. Identify best model ────────────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["accuracy"])
best_entry = results[best_name]

print(f"\n🏆  Best model : {best_name}  (accuracy = {best_entry['accuracy']:.4f})")


# ── 4. Plot — model accuracy comparison ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
names   = list(results.keys())
accs    = [results[n]["accuracy"] for n in names]
colors  = ["#4C72B0", "#DD8452", "#55A868"]

bars = ax.bar(names, accs, color=colors, edgecolor="white", linewidth=0.8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Accuracy")
ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{acc:.4f}", ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/7_model_accuracy.png", dpi=150)
plt.close()
print("\n✅  Saved 7_model_accuracy.png")


# ── 5. Plot — confusion matrix for best model ─────────────────────────────────
cm  = confusion_matrix(y_test, best_entry["y_pred"])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"])
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/8_confusion_matrix.png", dpi=150)
plt.close()
print("✅  Saved 8_confusion_matrix.png")


# ── 6. Plot — ROC curves ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
colors  = ["#4C72B0", "#DD8452", "#55A868"]
for (name, (fpr, tpr, _)), color in zip(roc_data.items(), colors):
    ax.plot(fpr, tpr, lw=2, color=color,
            label=f"{name} (AUC={results[name]['auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/9_roc_curves.png", dpi=150)
plt.close()
print("✅  Saved 9_roc_curves.png")


# ── 7. Feature importance (Random Forest) ────────────────────────────────────
rf_model    = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
fi_df       = pd.DataFrame({"feature": FEATURE_NAMES, "importance": importances})
fi_df       = fi_df.sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=fi_df, x="importance", y="feature",
            palette="viridis_r", ax=ax)
ax.set_title("Random Forest — Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
ax.set_ylabel("")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/10_feature_importance.png", dpi=150)
plt.close()
print("✅  Saved 10_feature_importance.png")


# ── 8. Save best model + scaler ───────────────────────────────────────────────
# Save best model
model_path  = os.path.join(MODELS_DIR, "best_model.pkl")
scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
meta_path   = os.path.join(MODELS_DIR, "model_meta.pkl")

with open(model_path,  "wb") as f:
    pickle.dump(best_entry["model"], f)
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
with open(meta_path,   "wb") as f:
    pickle.dump({"best_model_name": best_name, "features": FEATURE_NAMES}, f)

# Also save all three models for reference
all_models_path = os.path.join(MODELS_DIR, "all_models.pkl")
with open(all_models_path, "wb") as f:
    pickle.dump({n: r["model"] for n, r in results.items()}, f)

print(f"\n💾  Saved  → {model_path}")
print(f"💾  Saved  → {scaler_path}")
print(f"💾  Saved  → {all_models_path}")
print("\n✅  Training complete!")

# ── 9. Summary table ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
summary = pd.DataFrame([
    {"Model": n, "Accuracy": f"{r['accuracy']:.4f}",
     "AUC": f"{r['auc']:.4f}", "CV Accuracy": f"{r['cv_acc']:.4f}"}
    for n, r in results.items()
])
print(summary.to_string(index=False))
