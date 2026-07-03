"""
src/eda.py
----------
Exploratory Data Analysis — generates and saves all plots to notebooks/.
Run this after generate_dataset.py has been executed.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")            # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import seaborn as sns

# Make sure the feature extractor is importable when running from project root
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.feature_extractor import extract_features_bulk, FEATURE_NAMES

# ── Styling ───────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
SAVE_DIR = "notebooks"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("dataset/urls_dataset.csv")
print(f"Dataset shape : {df.shape}")
print(df["label"].value_counts().rename({0: "Legitimate", 1: "Phishing"}))

# Extract features for all URLs
features_df = extract_features_bulk(df["url"])
features_df["label"] = df["label"].values


# ── 1. Class distribution ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["label"].value_counts()
ax.bar(["Legitimate", "Phishing"], counts.values,
       color=["steelblue", "tomato"], edgecolor="white", linewidth=0.8)
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/1_class_distribution.png", dpi=150)
plt.close()
print("✅  Saved 1_class_distribution.png")


# ── 2. Feature distributions (URL length, dots, digits) ──────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
palette = {0: "steelblue", 1: "tomato"}

for ax, feat in zip(axes, ["url_length", "num_dots", "num_digits"]):
    sns.histplot(
        data=features_df, x=feat, hue="label",
        palette=palette, kde=True, ax=ax, alpha=0.6,
        legend=(feat == "url_length"),
    )
    ax.set_title(feat.replace("_", " ").title())

handles = [
    plt.Rectangle((0, 0), 1, 1, color="steelblue", alpha=0.6),
    plt.Rectangle((0, 0), 1, 1, color="tomato",    alpha=0.6),
]
axes[0].legend(handles, ["Legitimate", "Phishing"], title="Label")
plt.suptitle("Feature Distributions by Class", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/2_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 2_feature_distributions.png")


# ── 3. Correlation heatmap ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr = features_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/3_correlation_heatmap.png", dpi=150)
plt.close()
print("✅  Saved 3_correlation_heatmap.png")


# ── 4. Box plots — feature spread per class ───────────────────────────────────
plot_features = ["url_length", "num_dots", "num_hyphens",
                 "num_digits", "num_special_chars", "domain_length"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for ax, feat in zip(axes, plot_features):
    sns.boxplot(
        data=features_df, x="label", y=feat,
        hue="label", palette={0: "steelblue", 1: "tomato"},
        ax=ax, width=0.5, legend=False,
    )
    ax.set_xticklabels(["Legitimate", "Phishing"])
    ax.set_title(feat.replace("_", " ").title())
    ax.set_xlabel("")

plt.suptitle("Feature Spread: Legitimate vs Phishing", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/4_boxplots.png", dpi=150)
plt.close()
print("✅  Saved 4_boxplots.png")


# ── 5. Pairplot (subset of features) ─────────────────────────────────────────
subset = features_df[["url_length", "num_dots", "num_hyphens",
                       "num_digits", "label"]].copy()
subset["label"] = subset["label"].map({0: "Legitimate", 1: "Phishing"})

g = sns.pairplot(subset, hue="label",
                 palette={"Legitimate": "steelblue", "Phishing": "tomato"},
                 plot_kws={"alpha": 0.4, "s": 15})
g.fig.suptitle("Pairplot of Key Features", y=1.02, fontsize=13, fontweight="bold")
g.fig.savefig(f"{SAVE_DIR}/5_pairplot.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅  Saved 5_pairplot.png")


# ── 6. Suspicious keyword presence ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
kw_data = features_df.groupby(["label", "has_suspicious_keywords"]).size().unstack(fill_value=0)
kw_data.index = ["Legitimate", "Phishing"]
kw_data.columns = ["No Keyword", "Has Keyword"]
kw_data.plot(kind="bar", ax=ax, color=["steelblue", "tomato"],
             edgecolor="white", linewidth=0.8)
ax.set_title("Suspicious Keyword Presence", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
ax.set_xticklabels(["Legitimate", "Phishing"], rotation=0)
ax.legend(title="Keyword")
plt.tight_layout()
fig.savefig(f"{SAVE_DIR}/6_keyword_presence.png", dpi=150)
plt.close()
print("✅  Saved 6_keyword_presence.png")

print("\n✅  EDA complete — all plots saved in notebooks/")
